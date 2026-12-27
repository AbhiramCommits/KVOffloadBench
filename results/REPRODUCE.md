# How the committed results were made

## vLLM on an NVIDIA L4: `results/real`, `results/real_repeat`, `results/real_small_gpu`, `results/emulated_l4`

December 27, 2026, on a rented L4 (24 GB) with the `vllm/vllm-openai:v0.36.0` image and LMCache 0.6.0rc2. The commands are in [docs/RUNBOOK.md](../docs/RUNBOOK.md).

## Emulator on my M3 MacBook Air: everything else

November 17, 2026: 8 cores, 16 GB RAM, macOS 27.2.1, Python 3.11.14, torch 2.15.0, transformers 5.23.0.

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
kvoffloadbench gen-traces --out traces/ --seed 2024
kvoffloadbench bench-tiers --config configs/tiers_micro.yaml --out results/tiers/microbench.csv
kvoffloadbench validate --config configs/validate.yaml
kvoffloadbench replay --config configs/runs/dram_only.yaml
kvoffloadbench replay --config configs/runs/dram_nvme_remote.yaml
kvoffloadbench sweep --config configs/sweeps/main.yaml     # 28 minutes
kvoffloadbench analyze --results results/
```

- The first run measures gpt2 on the Mac's GPU and saves `results/calibration/engine_calibration.json`.
- `results/index.csv` has 66 rows: 64 sweep points and the 2 single replays.
- That sweep padded each prompt after its text, so few prompts shared a long prefix (hit rates of 3 to 30%). The padding now comes first. A new run gives higher hit rates and will not match these files.
- `results/validation/kv_correctness.json` was made again on December 27, 2026, without the old token check.
- macOS has no `O_DIRECT`, so the file tier used `F_NOCACHE`.
