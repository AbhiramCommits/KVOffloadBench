"""Does KV reloaded by LMCache give the same tokens as KV computed by vLLM?

Every prompt is answered greedily, one at a time:

* by vLLM without offload, twice from an empty cache and once from GPU cache;
* with offload, from an empty cache, then after the GPU cache was dropped (KV
  comes back from host memory), then after host memory was dropped too (KV
  comes back from the lower tier).

The fair comparison for a reload is the GPU-cache pass (``vs_gpu_cache``): both
start from cached KV and compute the same few tail tokens. A full recompute
(``vs_recomputed``) sends different batch shapes to the GPU, and bfloat16
rounding alone can then change a greedy token, with or without offload. A
reload pass only counts if the cache counters show that KV really came back.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import statistics
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from kvoffloadbench.config import EngineConfig, TierConfig, _build_engine, _build_tier
from kvoffloadbench.engines.base import GenerationRequest
from kvoffloadbench.engines.vllm_lmcache import VLLMEngine
from kvoffloadbench.env import fingerprint
from kvoffloadbench.traces.generate import iter_trace

log = logging.getLogger(__name__)


def compare(reference: list[list[int]], got: list[list[int]]) -> dict[str, Any]:
    """Sequence and token agreement; tokens after a first difference count as wrong."""
    same = [a == b for a, b in zip(reference, got, strict=True)]
    first = [
        next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))
        for a, b in zip(reference, got, strict=True)
    ]
    tokens = sum(len(a) for a in reference)
    return {
        "sequences": len(reference),
        "identical_sequences": sum(same),
        "tokens": tokens,
        "tokens_before_first_difference": sum(first),
        "first_difference_at": [None if s else i for s, i in zip(same, first, strict=True)],
    }


async def _one(engine: VLLMEngine, req: GenerationRequest) -> tuple[list[int], list[int]]:
    tokens, stamps = [], []
    async for event in engine.generate(req):
        tokens.append(event.token_id)
        stamps.append(event.timestamp_ns)
    return tokens, stamps


async def _pass(
    engine: VLLMEngine, reqs: list[GenerationRequest], label: str
) -> tuple[list[list[int]], dict[str, Any]]:
    engine.reset_stats()
    out = [
        (await _one(engine, dataclasses.replace(r, request_id=f"{label}-{r.request_id}")))[0]
        for r in reqs
    ]
    stats = engine.stats()
    store = stats["store"] or {}
    return out, {
        "prompt_tokens": stats["prompt_tokens"],
        "cached_prompt_tokens": stats["cached_prompt_tokens"],
        "bytes_restored_to_gpu": store.get("counters", {}).get("restore_bytes", 0),
        "bytes_offloaded_from_gpu": store.get("counters", {}).get("offload_bytes", 0),
        "l2_load_requests": store.get("l2_load_requests", {}),
    }


def _requests(raw: dict[str, Any]) -> list[GenerationRequest]:
    groups: dict[str, dict[str, Any]] = {}
    for rec in iter_trace(Path(raw["trace"])):
        groups.setdefault(str(rec["prefix_group"]), rec)
    chosen = list(groups.values())[: int(raw["prompts"])]
    return [
        GenerationRequest(
            request_id=str(rec["id"]),
            text=str(rec["text"]),
            max_tokens=int(raw["max_tokens"]),
            prompt_tokens=int(raw["prompt_tokens"]),
            prefix_group=str(rec["prefix_group"]),
        )
        for rec in chosen
    ]


async def run(config_path: str | Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(config_path).read_text())
    cfg: EngineConfig = _build_engine(raw["engine"], "engine")
    reqs = _requests(raw)

    engine = VLLMEngine(cfg, [], "reference")
    await engine.start()
    try:
        reference, _ = await _pass(engine, reqs, "cold")
        warm, warm_stats = await _pass(engine, reqs, "gpu")
        await engine.reset_gpu_cache()
        again, _ = await _pass(engine, reqs, "cold2")
    finally:
        await engine.close()
    results: dict[str, Any] = {
        "no_offload": {
            "recomputed": compare(reference, again),
            "from_gpu_cache": {**compare(reference, warm), **warm_stats},
        }
    }
    ok = warm_stats["cached_prompt_tokens"] > 0

    for case in raw["cases"]:
        tiers: list[TierConfig] = [
            _build_tier(t, f"{case['name']}[{i}]") for i, t in enumerate(case["tiers"])
        ]
        engine = VLLMEngine(
            dataclasses.replace(cfg, connector=str(case["connector"])), tiers, case["name"]
        )
        await engine.start()
        assert engine.server is not None
        try:
            passes: dict[str, Any] = {}
            for label in ("empty_cache", "from_host_memory", "from_lower_tier"):
                if label != "empty_cache":
                    await engine.reset_gpu_cache()
                    await asyncio.to_thread(engine.server.settled)
                if label == "from_lower_tier":
                    if len(tiers) == 1:
                        break
                    await asyncio.to_thread(engine.server.clear_l1)
                got, stats = await _pass(engine, reqs, label)
                passes[label] = {"vs_recomputed": compare(reference, got), **stats}
                if label != "empty_cache":
                    passes[label]["vs_gpu_cache"] = compare(warm, got)
                    ok &= stats["bytes_restored_to_gpu"] > 0
                if label == "from_lower_tier":
                    ok &= sum(stats["l2_load_requests"].values()) > 0
            results[case["name"]] = {
                "connector": case["connector"],
                "tiers": [t.kind for t in tiers],
                **passes,
            }
        finally:
            await engine.close()
    env = fingerprint()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": cfg.model,
        "gpu": env.get("gpus"),
        "versions": env.get("versions"),
        "prompts": len(reqs),
        "prompt_tokens_each": int(raw["prompt_tokens"]),
        "output_tokens_each": int(raw["max_tokens"]),
        "every_reload_pass_restored_kv": bool(ok),
        "results": results,
    }


def main(config: str | Path, out: str | Path) -> int:
    result = asyncio.run(run(config))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["results"], indent=2))
    # Fail if nothing was reloaded: agreement would then say nothing about offload.
    return 0 if result["every_reload_pass_restored_kv"] else 1


async def calibrate(config_path: str | Path) -> dict[str, Any]:
    """Prefill and decode cost of single requests on an otherwise idle vLLM engine."""
    raw = yaml.safe_load(Path(config_path).read_text())
    cfg = _build_engine(raw["engine"], "engine")
    lengths = [int(n) for n in raw["calibration"]["prompt_tokens"]]
    repeats = int(raw["calibration"]["repeats"])
    out_tokens = int(raw["calibration"]["output_tokens"])
    engine = VLLMEngine(cfg, [], "calibrate")
    await engine.start()
    ttft: dict[int, list[float]] = {n: [] for n in lengths}
    gaps: list[float] = []
    try:
        for rep in range(repeats + 1):  # the first round is warmup
            for n in lengths:
                name = f"cal-{rep}-{n}"
                req = GenerationRequest(name, name, out_tokens, 0.0, n, name)
                start = asyncio.get_running_loop().time()
                stream = engine.generate(req)
                stamps: list[int] = []
                async for event in stream:
                    if not stamps:
                        first_s = asyncio.get_running_loop().time() - start
                    stamps.append(event.timestamp_ns)
                if rep:
                    ttft[n].append(first_s * 1000.0)
                    gaps.extend((b - a) / 1e6 for a, b in pairwise(stamps))
    finally:
        await engine.close()
    med = {n: statistics.median(v) for n, v in ttft.items()}
    # Least-squares slope: the fixed per-request cost is not charged per token.
    mx, my = statistics.mean(lengths), statistics.mean(med.values())
    slope = sum((n - mx) * (med[n] - my) for n in lengths) / sum((n - mx) ** 2 for n in lengths)
    return {
        "calibration_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "model": cfg.model,
        "device": "cuda",
        "gpus": fingerprint(include_pip_freeze=False).get("gpus"),
        "engine": "vllm",
        "prefill_ms_per_token": slope,
        "decode_ms_per_token": statistics.median(gaps),
        "ttft_ms_by_prompt_tokens": {str(n): med[n] for n in lengths},
        "repeats": repeats,
        "notes": (
            "Single requests on an idle vLLM engine. prefill_ms_per_token is the slope of "
            "median TTFT over prompt length; decode_ms_per_token is the median token gap."
        ),
    }


def calibrate_main(config: str | Path, out: str | Path) -> int:
    result = asyncio.run(calibrate(config))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
    return 0
