"""The parts of the real engine that can be checked without a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from kvoffloadbench.analysis.compare import KEYS, METRICS, compare, summary
from kvoffloadbench.config import TierConfig, load_sweep
from kvoffloadbench.engines.base import EngineUnavailable, GenerationRequest
from kvoffloadbench.engines.lmcache_server import parse_metrics, server_command, total
from kvoffloadbench.engines.tokens import PromptBuilder
from kvoffloadbench.engines.vllm_lmcache import store_stats
from kvoffloadbench.harness.sweep import engine_key
from kvoffloadbench.validate_real import compare as compare_tokens

ROOT = Path(__file__).resolve().parents[1]
DRAM = TierConfig(kind="dram", capacity_mib=512)
NVME = TierConfig(kind="nvme", capacity_mib=1024, path="unused")
REMOTE = TierConfig(kind="remote_tcp", capacity_mib=2048, endpoint="127.0.0.1:6390")


class WordTokenizer:
    vocab_size = 5000

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [len(word) for word in text.split()]


def _adapters(tiers: list[TierConfig], connector: str = "lmcache") -> list[dict]:
    cmd = server_command(tiers, connector, Path("/tmp/x"), 1, 2, 256)
    return [json.loads(cmd[i + 1]) for i, a in enumerate(cmd) if a == "--l2-adapter"]


def test_tiers_become_lmcache_levels_in_order() -> None:
    cmd = server_command([DRAM, NVME, REMOTE], "lmcache", Path("/tmp/x"), 1, 2, 256)
    assert cmd[cmd.index("--l1-size-gb") + 1] == "0.5"
    adapters = _adapters([DRAM, NVME, REMOTE])
    assert [a["type"] for a in adapters] == ["fs_native", "resp"]
    assert [a["max_capacity_gb"] for a in adapters] == [1.0, 2.0]
    assert adapters[1]["port"] == 6390


def test_nixl_connector_uses_nixl_for_nvme() -> None:
    (adapter,) = _adapters([DRAM, NVME], "nixl")
    assert (adapter["type"], adapter["backend"]) == ("nixl_store_dynamic", "POSIX")


def test_unsupported_tier_is_refused_not_ignored() -> None:
    block = TierConfig(kind="nvmeof_block", path="/dev/nvme1n1")
    with pytest.raises(EngineUnavailable):
        server_command([DRAM, block], "lmcache", Path("/tmp/x"), 1, 2, 256)


def test_initial_host_memory_is_a_whole_number() -> None:
    cmd = server_command([TierConfig(kind="dram", capacity_mib=2390)], "lmcache", Path("/x"), 1, 2, 256)
    assert cmd[cmd.index("--l1-size-gb") + 1] == "2.33398"
    assert cmd[cmd.index("--l1-init-size-gb") + 1] == "3"


def test_store_stats_only_counts_the_window() -> None:
    def scrape(chunks: int, l1: int, loads: int, copies: int) -> str:
        return (
            "# HELP x y\n"
            f'lmcache_mp_num_chunks_loaded_total{{cache_salt="a",worker_id="1"}} {chunks}\n'
            f'lmcache_mp_l0_l1_load_throughput_GB_per_second_count{{device="cuda:0"}} {copies}\n'
            f'lmcache_mp_l0_l1_load_throughput_GB_per_second_sum{{device="cuda:0"}} {10 * copies}\n'
            f'lmcache_mp_l1_write_chunks_total{{cache_salt="a"}} {chunks}\n'
            f'lmcache_mp_l2_prefetch_load_completed_chunks_total{{cache_salt="a"}} {10 * loads}\n'
            f'lmcache_mp_lookup_hit_l1_tokens_total{{cache_salt="a"}} {l1}\n'
            f'lmcache_mp_l2_load_completed_requests_total{{l2_name="resp"}} {loads}\n'
        )

    before, after = parse_metrics(scrape(100, 256, 1, 2)), parse_metrics(scrape(350, 768, 4, 7))
    stats = store_stats(before, after, ["dram", "remote_tcp"], 1_000_000)
    assert stats["counters"]["restore_bytes"] == 250_000_000
    assert stats["counters"]["offload_bytes"] == 220_000_000  # 250 written, 30 came from Redis
    assert stats["counters"]["restore_seconds"] == pytest.approx(0.025)  # at 10 GB/s
    assert stats["hit_distribution"] == [512, 0]
    assert stats["l2_load_requests"] == {"remote_tcp": 3}
    assert total(after, "lmcache_mp_num_chunks_loaded_total", cache_salt="b") == 0


def test_requests_of_a_group_share_their_context_even_when_the_text_differs() -> None:
    build = PromptBuilder(WordTokenizer()).build
    short = build(GenerationRequest("a", "one two", prompt_tokens=300, prefix_group="g"))
    longer = build(GenerationRequest("b", "a much longer turn", prompt_tokens=900, prefix_group="g"))
    other = build(GenerationRequest("c", "one two", prompt_tokens=900, prefix_group="h"))
    assert (len(short), len(longer)) == (300, 900)
    assert longer[:298] == short[:298]
    assert longer[-4:] == [1, 4, 6, 4]
    assert other[:298] != short[:298]


def test_real_and_emulated_sweeps_cover_the_same_cells() -> None:
    sweeps = [load_sweep(ROOT / f"configs/sweeps/{n}.yaml") for n in ("main", "real_l4", "emulated_l4")]
    cells = [
        {(r.tier_chain, r.capacity_label, r.workload.trace, r.workload.request_rate, r.workload.context_tokens) for r in runs}
        for runs in sweeps
    ]
    # The real sweep also has 12 runs without any offload tier.
    alone = {c for c in cells[1] if c[0] == "gpu_only"}
    assert len(alone) == 12
    assert cells[0] == cells[1] - alone == cells[2]
    assert {r.engine.mode for r in sweeps[1]} == {"real"}
    # One engine start per tier layout, not per cell.
    assert len({engine_key(r) for r in sweeps[1]}) == 8


def test_token_comparison_finds_the_first_difference() -> None:
    result = compare_tokens([[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 9, 6]])
    assert result["identical_sequences"] == 1
    assert result["first_difference_at"] == [None, 1]
    assert result["tokens_before_first_difference"] == 4


def test_emulator_error_is_emulated_over_real() -> None:
    cell = dict(zip(KEYS, ["dram_only", "medium", "t", 1, 4096], strict=True))
    real = pd.DataFrame([{**cell, **dict.fromkeys(METRICS, 10.0)}])
    emulated = pd.DataFrame([{**cell, **dict.fromkeys(METRICS, 25.0)}])
    frame = compare(real, emulated)
    assert frame.loc[0, "ttft_p50_ms_ratio"] == 2.5
    assert set(summary(frame)["median_abs_error"]) == {15.0}
