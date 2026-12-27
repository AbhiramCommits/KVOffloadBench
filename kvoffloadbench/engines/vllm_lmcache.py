"""vLLM engine with KV offload through an LMCache server.

vLLM runs in this process and attaches to a separate ``lmcache server`` with
``LMCacheMPConnector``. The server holds host DRAM (L1) and the lower tiers
(L2); see :mod:`kvoffloadbench.engines.lmcache_server`. Without tiers the same
class is a plain vLLM engine, which the correctness check uses as reference.

This module imports cleanly without vLLM installed; construction raises
:class:`EngineUnavailable` so the factory can degrade to the emulated engine.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from kvoffloadbench.config import EngineConfig, TierConfig
from kvoffloadbench.engines.base import EngineUnavailable, GenerationRequest, TokenEvent
from kvoffloadbench.engines.lmcache_server import LMCacheServer, Sample, total
from kvoffloadbench.engines.tokens import PromptBuilder

log = logging.getLogger(__name__)

CHUNK_TOKENS = 256
_MP = "lmcache_mp_"


class VLLMEngine:
    """Real serving engine: vLLM, optionally offloading through LMCache."""

    mode = "real"
    name = "vllm"

    def __init__(
        self,
        cfg: EngineConfig,
        tiers: list[TierConfig],
        run_name: str = "run",
        workdir: str | Path = "results/cache/lmcache",
    ) -> None:
        self.cfg = cfg
        self.tiers = tiers
        self.run_name = run_name
        self.server = (
            LMCacheServer(tiers, cfg.connector, Path(workdir), CHUNK_TOKENS) if tiers else None
        )
        self.selection_reason = (
            f"CUDA + vLLM available; LMCacheMPConnector, L2 via {cfg.connector}"
            if tiers
            else "CUDA + vLLM available; no offload"
        )
        self._engine: Any = None
        self._salt = run_name
        self._prompts: PromptBuilder | None = None
        self._baseline: list[Sample] = []
        self._requests = 0
        self._tokens = 0
        self._cached_tokens = 0
        self._prompt_tokens = 0

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if self._engine is not None:
            return
        import torch

        if not torch.cuda.is_available():
            raise EngineUnavailable(
                "vLLM engine requires CUDA; no CUDA device is visible. "
                "Use mode='emulated' or run on a GPU host."
            )
        # Reading the GPU's name for the manifest starts CUDA here, and a forked
        # engine process cannot start it again.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        try:
            from transformers import AutoTokenizer
            from vllm.config import KVTransferConfig
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
        except Exception as exc:
            raise EngineUnavailable(f"vLLM is not importable: {type(exc).__name__}: {exc}") from exc

        self._prompts = PromptBuilder(AutoTokenizer.from_pretrained(self.cfg.model))
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "tensor_parallel_size": self.cfg.tensor_parallel,
            "max_model_len": self.cfg.max_model_len,
            "gpu_memory_utilization": self.cfg.gpu_memory_utilization,
            "max_num_seqs": self.cfg.max_num_seqs,
            "enable_prefix_caching": True,
        }
        if self.cfg.dtype != "auto":
            kwargs["dtype"] = self.cfg.dtype
        if self.cfg.gpu_kv_cache_mib is not None:
            kwargs["kv_cache_memory_bytes"] = self.cfg.gpu_kv_cache_mib * 1024 * 1024
        if self.server is not None:
            await asyncio.to_thread(self.server.start)
            kwargs["kv_transfer_config"] = KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "lmcache.mp.host": "localhost",
                    "lmcache.mp.port": self.server.port,
                    # The default sharing mode needs vLLM to size the GPU cache
                    # itself; this one works with a fixed size.
                    "lmcache.mp.use_vmm_api": False,
                },
            )
        try:
            self._engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
        except Exception as exc:
            if self.server is not None:
                self.server.stop()
            raise EngineUnavailable(
                f"could not construct vLLM engine: {type(exc).__name__}: {exc}"
            ) from exc

    async def begin_run(self, run_name: str) -> None:
        """Isolate the next run from earlier ones on the same engine.

        The salt becomes part of every cache key, in vLLM and in LMCache, so
        nothing stored by an earlier run can be hit.
        """
        self.run_name = run_name
        self._salt = run_name
        await self.reset_gpu_cache()
        if self.server is not None:
            await asyncio.to_thread(self.server.settled)
            await asyncio.to_thread(self.server.clear_l1)
        self.reset_stats()

    async def reset_gpu_cache(self) -> None:
        for _ in range(50):
            if await self._engine.reset_prefix_cache():
                return
            await asyncio.sleep(0.1)
        raise RuntimeError("vLLM did not reset its prefix cache; are requests still running?")

    async def close(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            await asyncio.to_thread(engine.shutdown)
        if self.server is not None:
            await asyncio.to_thread(self.server.stop)

    # -- generation ---------------------------------------------------------

    async def generate(self, req: GenerationRequest) -> AsyncIterator[TokenEvent]:
        from vllm import SamplingParams

        assert self._engine is not None and self._prompts is not None, "call start() first"
        # Fixed output length: the trace says how many tokens to generate.
        sampling = SamplingParams(
            temperature=req.temperature, max_tokens=req.max_tokens, seed=req.seed, ignore_eos=True
        )
        token_ids = self._prompts.build(req)[: self.cfg.max_model_len - req.max_tokens]
        prompt = {"prompt_token_ids": token_ids, "cache_salt": self._salt}
        emitted = 0
        async for output in self._engine.generate(prompt, sampling, req.request_id):
            now = time.perf_counter_ns()
            if not output.outputs:
                continue
            out_ids = output.outputs[0].token_ids
            if emitted == 0 and len(out_ids) > 0:
                self._requests += 1
                self._prompt_tokens += len(token_ids)
                self._cached_tokens += int(output.num_cached_tokens or 0)
            while emitted < len(out_ids):
                self._tokens += 1
                yield TokenEvent(int(out_ids[emitted]), now, is_first=emitted == 0)
                emitted += 1

    # -- stats --------------------------------------------------------------

    def reset_stats(self) -> None:
        self._requests = 0
        self._tokens = 0
        self._cached_tokens = 0
        self._prompt_tokens = 0
        if self.server is not None:
            self._baseline = self.server.settled()

    def stats(self) -> dict[str, Any]:
        rate = self._cached_tokens / self._prompt_tokens if self._prompt_tokens else 0.0
        return {
            "mode": self.mode,
            "engine": self.name,
            "connector": self.cfg.connector,
            "model": self.cfg.model,
            "model_shape": self.cfg.model_shape.to_dict(),
            "mode_selection_reason": self.selection_reason,
            "requests": self._requests,
            "tokens_generated": self._tokens,
            "prompt_tokens": self._prompt_tokens,
            "cached_prompt_tokens": self._cached_tokens,
            "prefix_cache_hit_rate": rate,
            "store": self._store_stats() if self.server is not None else None,
            "lmcache_command": self.server.command if self.server is not None else None,
        }

    def _store_stats(self) -> dict[str, Any]:
        assert self.server is not None
        chunk = self.cfg.model_shape.bytes_per_token * self.server.chunk_size
        return store_stats(
            self._baseline, self.server.settled(), [t.kind for t in self.tiers], chunk
        )


def store_stats(
    before: list[Sample], after: list[Sample], kinds: list[str], chunk_bytes: int
) -> dict[str, Any]:
    """LMCache's own counters over a run, in the shape TieredKVStore reports."""

    def delta(name: str, **labels: str) -> float:
        return total(after, _MP + name, **labels) - total(before, _MP + name, **labels)

    # LMCache reports the speed of every copy between GPU and host memory, but
    # no total time, so time is bytes over the mean speed of the copies.
    def seconds(moved: int, copy: str) -> float:
        name = f"l0_l1_{copy}_throughput_GB_per_second"
        copies, speeds = delta(f"{name}_count"), delta(f"{name}_sum")
        return moved / (speeds / copies * 1e9) if speeds > 0 else 0.0

    # Chunks loaded from a lower tier are written to host memory too.
    from_l2 = delta("l2_prefetch_load_completed_chunks_total")
    offload_bytes = int(delta("l1_write_chunks_total") - from_l2) * chunk_bytes
    restore_bytes = int(delta("num_chunks_loaded_total")) * chunk_bytes
    adapters = {"nvme": ("fs_native", "nixl_store_dynamic"), "remote_tcp": ("resp",)}
    loads = {
        kind: int(sum(delta("l2_load_completed_requests_total", l2_name=n) for n in names))
        for kind, names in adapters.items()
        if kind in kinds
    }
    l1_tokens = int(delta("lookup_hit_l1_tokens_total"))
    l2_tokens = int(delta("lookup_hit_l2_tokens_total"))
    return {
        "source": "LMCache /metrics, difference over the measured window",
        "counters": {
            "offload_bytes": offload_bytes,
            "offload_seconds": seconds(offload_bytes, "store"),
            "restore_bytes": restore_bytes,
            "restore_seconds": seconds(restore_bytes, "load"),
        },
        # Tokens found in host memory, then tokens that had to come from L2.
        "hit_distribution": [l1_tokens, l2_tokens] if len(kinds) > 1 else [l1_tokens],
        "l2_load_requests": loads,
        "raw": {
            f"{name}{sorted(labels.items())}": value - before_value
            for (name, labels, value), before_value in _paired(before, after)
            if value != before_value
        },
    }


def _paired(before: list[Sample], after: list[Sample]) -> list[tuple[Sample, float]]:
    old = {(name, tuple(sorted(labels.items()))): value for name, labels, value in before}
    return [
        (sample, old.get((sample[0], tuple(sorted(sample[1].items()))), 0.0))
        for sample in after
        if sample[0].startswith(_MP) and sample[0].endswith(("_total", "_sum", "_count"))
    ]
