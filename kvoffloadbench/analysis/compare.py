"""Cell-by-cell comparison of an emulated sweep with the same sweep on vLLM."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEYS = ["tier_chain", "capacity_label", "trace", "request_rate", "context_tokens"]
METRICS = ["ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms", "goodput_req_s", "prefix_cache_hit_rate"]


def compare(real: pd.DataFrame, emulated: pd.DataFrame) -> pd.DataFrame:
    """One row per cell in both sweeps, with the emulated / real ratio."""
    frame = real[KEYS + METRICS].merge(
        emulated[KEYS + METRICS], on=KEYS, suffixes=("_real", "_emulated"), validate="1:1"
    )
    for metric in METRICS:
        measured = frame[f"{metric}_real"]
        frame[f"{metric}_ratio"] = (frame[f"{metric}_emulated"] / measured).where(measured > 0)
    return frame


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Typical and worst error per metric over all cells."""
    rows = []
    for metric in METRICS:
        real, emulated = frame[f"{metric}_real"], frame[f"{metric}_emulated"]
        ratio = frame[f"{metric}_ratio"].dropna()
        rows.append(
            {
                "metric": metric,
                "cells": len(frame),
                "median_abs_error": (emulated - real).abs().median(),
                "median_ratio": ratio.median(),
                "min_ratio": ratio.min(),
                "max_ratio": ratio.max(),
                "rank_correlation": real.rank().corr(emulated.rank()),
            }
        )
    return pd.DataFrame(rows)


def main(real: str | Path, emulated: str | Path, out: str | Path) -> int:
    frame = compare(
        pd.read_csv(Path(real) / "index.csv"), pd.read_csv(Path(emulated) / "index.csv")
    )
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.round(4).to_csv(path, index=False)
    table = summary(frame).round(3)
    table.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print(table.to_string(index=False))
    return 0
