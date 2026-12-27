"""Do KV-shaped blocks come back from every storage tier unchanged?

Random KV-shaped tensors are written to every tier and read back; SHA-256 and
``torch.equal`` must both pass. The tiered store is then forced to demote every
block to the last (remote) tier and the same checks are repeated.

This covers the emulator's own tiers. Its output tokens are random numbers, so
they say nothing about KV; :mod:`kvoffloadbench.validate_real` compares tokens
on vLLM.

Results go to ``results/validation/kv_correctness.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from kvoffloadbench.config import ConfigError, ModelShape, TierConfig
from kvoffloadbench.target.launcher import TargetHandle, start_target
from kvoffloadbench.tiers.base import KVTier, TierUnavailable
from kvoffloadbench.tiers.dram import DRAMTier
from kvoffloadbench.tiers.nvme import NVMeTier
from kvoffloadbench.tiers.remote_tcp import RemoteTCPTier
from kvoffloadbench.tiers.tiered_store import TieredKVStore, build_tier

log = logging.getLogger(__name__)


@dataclass
class Block:
    block_id: str
    data: bytes
    tensor: Any


def _next_pow2(value: int) -> int:
    return 1 << max(0, math.ceil(math.log2(value)))


def _make_blocks(shape: ModelShape, count: int, seed: int) -> list[Block]:
    import torch

    g = torch.Generator().manual_seed(seed)
    tensor_shape = (
        shape.block_tokens,
        shape.layers,
        2,
        shape.kv_heads,
        shape.head_dim,
    )
    blocks: list[Block] = []
    for i in range(count):
        tensor = torch.randn(tensor_shape, generator=g, dtype=torch.float16)
        data = tensor.numpy().tobytes()
        block_id = hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:24]
        blocks.append(Block(block_id=block_id, data=data, tensor=tensor))
    return blocks


def _check_blocks(tier: KVTier, blocks: list[Block]) -> dict[str, Any]:
    import torch

    shape = tuple(blocks[0].tensor.shape)
    mismatches = 0
    sha_mismatches = 0
    for block in blocks:
        tier.put(block.block_id, block.data)
    for block in blocks:
        got = tier.get(block.block_id)
        if got is None:
            mismatches += 1
            continue
        if hashlib.sha256(got).digest() != hashlib.sha256(block.data).digest():
            sha_mismatches += 1
        try:
            tensor = torch.frombuffer(bytearray(got), dtype=torch.float16).reshape(shape)
            if not torch.equal(tensor, block.tensor):
                mismatches += 1
        except (RuntimeError, ValueError):
            mismatches += 1
    return {
        "tier": tier.name,
        "kind": tier.kind,
        "blocks_compared": len(blocks),
        "byte_mismatches": mismatches,
        "sha_mismatches": sha_mismatches,
        "io_mode": tier.io_mode,
        "capacity_bytes": tier.capacity_bytes,
        "block_bytes": tier.block_bytes,
    }


def _build_chain(
    block_bytes: int,
    block_kib: int,
    dram_mib: int,
    nvme_path: str,
    nvme_mib: int,
    remote_endpoint: str | None = None,
    remote_mib: int = 256,
    include_remote: bool = True,
) -> TieredKVStore:
    tiers: list[KVTier] = [
        DRAMTier(name="dram", capacity_bytes=dram_mib * 1024 * 1024, block_bytes=block_kib * 1024)
    ]
    if nvme_mib > 0:
        tiers.append(
            NVMeTier(
                name="nvme",
                path=nvme_path,
                capacity_bytes=nvme_mib * 1024 * 1024,
                block_bytes=block_kib * 1024,
            )
        )
    if include_remote and remote_endpoint:
        tiers.append(
            RemoteTCPTier(
                name="remote_tcp",
                endpoint=remote_endpoint,
                capacity_bytes=remote_mib * 1024 * 1024,
                block_bytes=block_kib * 1024,
            )
        )
    return TieredKVStore(tiers, name="validation_chain")


def run_validation(
    config_path: str | Path = "configs/validate.yaml",
    out_path: str | Path = "results/validation/kv_correctness.json",
) -> dict[str, Any]:
    raw = yaml.safe_load(Path(config_path).read_text())
    if not isinstance(raw, dict):
        raise ConfigError("validation config must be a mapping")
    shape_raw = raw.get("shape") or {}
    shape = ModelShape(
        layers=int(shape_raw.get("layers", 80)),
        kv_heads=int(shape_raw.get("kv_heads", 8)),
        head_dim=int(shape_raw.get("head_dim", 128)),
        dtype=str(shape_raw.get("dtype", "float16")),
        block_tokens=int(shape_raw.get("block_tokens", 16)),
    )
    block_bytes = shape.bytes_per_block
    block_kib = max(4, _next_pow2(math.ceil(block_bytes / 1024)))
    if block_kib * 1024 < block_bytes:
        block_kib *= 2
    count = int(raw.get("blocks", 8))
    seed = int(raw.get("seed", 7))
    tier_cfg = raw.get("tiers") or {}
    nvme_cfg = tier_cfg.get("nvme") or {}
    remote_cfg = tier_cfg.get("remote") or {}
    dram_cfg = tier_cfg.get("dram") or {}
    nvmeof_cfg = tier_cfg.get("nvmeof") or {}

    blocks = _make_blocks(shape, count, seed)
    remote_endpoint = remote_cfg.get("endpoint")
    target: TargetHandle | None = None
    tiers_checked: list[str] = []
    roundtrip: list[dict[str, Any]] = []
    tiered_result: dict[str, Any] = {}
    try:
        if remote_endpoint:
            target = start_target(
                str(remote_endpoint),
                remote_cfg.get("target_path", "results/cache/validate/target.bin"),
                int(remote_cfg.get("target_capacity_mib", 256)),
            )
        specs = [
            TierConfig(
                kind="dram",
                capacity_mib=int(dram_cfg.get("capacity_mib", 32)),
                block_size_kib=block_kib,
            ),
            TierConfig(
                kind="nvme",
                capacity_mib=int(nvme_cfg.get("capacity_mib", 256)),
                path=nvme_cfg.get("path", "results/cache/validate/nvme.bin"),
                block_size_kib=block_kib,
            ),
        ]
        if remote_endpoint:
            specs.append(
                TierConfig(
                    kind="remote_tcp",
                    capacity_mib=int(remote_cfg.get("capacity_mib", 256)),
                    endpoint=str(remote_endpoint),
                    block_size_kib=block_kib,
                )
            )
        nvmeof_device = os.environ.get("KVOB_NVMEOF_DEV")
        if nvmeof_device:
            specs.append(
                TierConfig(
                    kind="nvmeof_block",
                    capacity_mib=int(nvmeof_cfg.get("capacity_mib", 256)),
                    path=nvmeof_device,
                    block_size_kib=block_kib,
                )
            )
        for spec in specs:
            try:
                tier = build_tier(spec, name=spec.kind)
            except TierUnavailable as exc:
                log.warning("validation skips %s: %s", spec.kind, exc)
                continue
            try:
                result = _check_blocks(tier, blocks)
                roundtrip.append(result)
                tiers_checked.append(spec.kind)
            finally:
                tier.close()

        # Tiered store: small DRAM forces demotion to NVMe, then to remote.
        chain = _build_chain(
            block_bytes=block_bytes,
            block_kib=block_kib,
            dram_mib=max(1, count // 4),
            nvme_path=str(nvme_cfg.get("path", "results/cache/validate/nvme.bin")),
            nvme_mib=int(nvme_cfg.get("capacity_mib", 256)),
            remote_endpoint=str(remote_endpoint) if remote_endpoint else None,
            remote_mib=int(remote_cfg.get("capacity_mib", 256)),
        )
        try:
            for block in blocks:
                chain.put(block.block_id, block.data)
            before = [t.contains(b.block_id) for t in chain.tiers for b in blocks]
            moved = chain.demote_all_to_last()
            last = chain.tiers[-1]
            in_last = sum(1 for b in blocks if last.contains(b.block_id))
            mismatch = 0
            for block in blocks:
                got = last.get(block.block_id)
                if got is None or hashlib.sha256(got).digest() != hashlib.sha256(block.data).digest():
                    mismatch += 1
            promoted_mismatch = 0
            for block in blocks:
                got = chain.get(block.block_id)
                if got is None or hashlib.sha256(got).digest() != hashlib.sha256(block.data).digest():
                    promoted_mismatch += 1
            tiered_result = {
                "chain": [t.kind for t in chain.tiers],
                "blocks_put": len(blocks),
                "blocks_in_last_tier": in_last,
                "demoted_blocks": moved,
                "last_tier": last.kind,
                "byte_mismatches": mismatch,
                "promoted_read_mismatches": promoted_mismatch,
                "tier_stats": chain.stats(),
                "_before": sum(before),
            }
        finally:
            chain.close()

        byte_mismatches = sum(r["byte_mismatches"] for r in roundtrip) + int(
            tiered_result.get("byte_mismatches", 0)
        ) + int(tiered_result.get("promoted_read_mismatches", 0))
        validation: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "model_shape": shape.to_dict(),
            "block_bytes": block_bytes,
            "block_size_kib": block_kib,
            "tiers_checked": tiers_checked,
            "roundtrip": roundtrip,
            "blocks_compared": sum(r["blocks_compared"] for r in roundtrip)
            + len(blocks) * 2,
            "byte_mismatches": byte_mismatches,
            "sha_mismatches": sum(r["sha_mismatches"] for r in roundtrip),
            "tiered_store": {k: v for k, v in tiered_result.items() if k != "_before"},
            "tiered_store_blocks_tracked_before": tiered_result.get("_before"),
        }
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(validation, indent=2, sort_keys=True))
        log.warning(
            "validation: blocks=%d byte_mismatches=%d -> %s",
            validation["blocks_compared"],
            validation["byte_mismatches"],
            out,
        )
        return validation
    finally:
        if target is not None:
            target.stop()


def main(config: str | Path = "configs/validate.yaml", out: str | Path = "results/validation/kv_correctness.json") -> int:
    result = run_validation(config, out)
    ok = result["byte_mismatches"] == 0 and result["sha_mismatches"] == 0
    print(
        f"tiers={result['tiers_checked']} blocks={result['blocks_compared']} "
        f"byte_mismatches={result['byte_mismatches']}"
    )
    return 0 if ok else 1
