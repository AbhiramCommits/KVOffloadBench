# KVOffloadBench

I built this to see what happens when an LLM server moves its KV cache off the GPU, to host memory, local disk or a remote store.
It replays long-context, agent and RAG traces at fixed request rates and records time to first token, goodput, hit rate and the KV bytes moved.
It runs on vLLM + LMCache, or on an emulator that needs no GPU.

**Hardware:** one rented NVIDIA L4 (24 GB) with vLLM 0.36.0, LMCache 0.6.0rc2 and Qwen2.5-1.5B-Instruct. The disk and TCP measurements are from my M3 MacBook Air.

## Results on vLLM + LMCache

### Offloading did not help these traces

Long-context trace, 4 GiB GPU cache, 2,390 MiB host cache ([results/real](results/real/index.csv)). Each cell is TTFT p50 in ms / requests per second that met the limits (first token in 4 s, 120 ms per token).

| Context | Rate | GPU cache only | + host memory | + disk | + disk + Redis |
|---:|---:|---:|---:|---:|---:|
| 4k | 1 | 53 / 1.00 | 69 / 1.00 | 69 / 1.00 | 80 / 1.00 |
| 4k | 8 | 536 / 7.73 | 597 / 7.73 | 604 / 7.73 | 670 / 7.73 |
| 16k | 1 | 125 / 1.00 | 144 / 1.00 | 156 / 1.00 | 143 / 1.00 |
| 16k | 4 | 1,824 / 3.47 | 1,882 / 3.27 | 1,881 / 3.13 | 1,975 / 2.87 |
| 16k | 8 | 9,719 / 1.60 | 9,831 / 1.67 | 9,986 / 1.73 | 9,811 / 1.73 |
| 32k | 1 | 544 / 1.00 | 554 / 1.00 | 568 / 1.00 | 560 / 1.00 |
| 32k | 4 | 9,784 / 0.13 | 9,934 / 0.13 | 9,964 / 0.13 | 10,070 / 0.13 |

- TTFT p50 was worse with offloading in 37 of 40 comparisons. The other three were about 2% better, which is also how much a repeat run usually differs.
- The hit rate was the same with and without offloading (0.75 to 0.84 on this trace). The shared prefixes stayed in the GPU cache, so the lower tiers had almost nothing to add.
- The 64 runs with offloading wrote 190 GiB of KV and read back 2 GiB, nearly all from host memory. Only the two runs with the smallest host cache read anything from a lower tier.
- I cut the GPU cache to 1 GiB to force reuse from the lower tiers. It did not: the hit rate stayed the same and offloading was slower in all 18 comparisons ([results/real_small_gpu](results/real_small_gpu/index.csv)).
- 16k at 8 requests per second, and 32k at 4, are more than this GPU can serve.

I ran all 76 cells twice. TTFT p50 changed by 2% at the median and 13% at most; goodput changed by up to 14% ([results/real_repeat](results/real_repeat/index.csv)).

### Reloaded KV gives the same tokens

12 prompts of 8,256 tokens, 64 greedy tokens each. The GPU cache is cleared, 2.6 GiB of KV is loaded back, and the output is compared with a full recompute ([results/validation/kv_correctness_real.json](results/validation/kv_correctness_real.json)).

| KV loaded from | Matching tokens |
|---|---:|
| Host memory | 768 / 768 |
| Disk, `O_DIRECT` | 768 / 768 |
| Disk through NIXL (POSIX) | 768 / 768 |
| Redis over TCP | 768 / 768 |

The prompt length matters. With 8,192-token prompts only 6 of 12 outputs matched a recompute, and vLLM's own GPU cache matched 5 of 12. The cached and recomputed runs then split the prompt differently, and rounding changes a token. I did not save that run.

### How wrong the emulator is

The emulator calibrated on the L4 against vLLM, 64 matching cells ([results/tables/real_vs_emulated.csv](results/tables/real_vs_emulated.csv)).

| Metric | Median emulated / real | Range | Rank correlation |
|---|---:|---:|---:|
| TTFT p50 | 0.70 | 0.10 to 3.66 | 0.88 |
| TTFT p99 | 1.16 | 0.16 to 5.07 | 0.83 |
| Time per token p50 | 0.64 | 0.07 to 1.10 | 0.86 |
| Goodput | 1.00 | 0.33 to 29 | 0.80 |

It mostly gets the order of the cells right, but not the milliseconds. It has no GPU cache and does not batch requests like vLLM does. I use it to test the pipeline, not to predict latency.

## Storage speed on the Mac

Sequential reads, queue depth 8 ([results/tiers/microbench.csv](results/tiers/microbench.csv)).

| Tier | Block | GiB/s | p50 us | p99 us |
|---|---:|---:|---:|---:|
| Local SSD | 256 KiB | 2.94 | 335 | 971 |
| Local SSD | 1 MiB | 3.50 | 1,175 | 3,163 |
| TCP target | 256 KiB | 1.09 | 987 | 2,959 |
| TCP target | 1 MiB | 1.65 | 2,864 | 9,211 |

## What was and was not validated

Validated:
- vLLM + LMCache end to end on one GPU, with host memory, disk and Redis.
- Token-exact reload from every tier above, and through NIXL's POSIX backend.

Not validated:
- NVMe-oF. The code and setup scripts are here, but I never had a target to run them on.
- A network between the server and Redis. Redis ran on the same host.
- The Llama-3.3-70B table in [results/tables/storage_requirements.md](results/tables/storage_requirements.md). It is arithmetic from the model's shape.
- The older sweep in `results/index.csv` and the figures. They come from the emulator on my Mac, and its prompts shared little text.

## How to run

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
kvoffloadbench gen-traces --out traces/ --seed 2024
kvoffloadbench sweep --config configs/sweeps/smoke.yaml    # emulator
```

On an NVIDIA GPU, with the setup in [docs/RUNBOOK.md](docs/RUNBOOK.md):

```bash
kvoffloadbench validate-real
kvoffloadbench sweep --config configs/sweeps/real_l4.yaml
kvoffloadbench compare
```

With `engine.mode: real`, a run stops with an error if vLLM or the connector is missing. It does not fall back to the emulator.

## Limitations

- One small model on one GPU, with 15-second windows. Slow cells complete few requests, so their p99 is rough.
- These traces reuse a few prefixes over and over. A workload with many idle conversations that come back later is where offloading should pay off, and I have not measured one.
- LMCache writes each block to all the lower tiers. The emulator moves blocks down one tier at a time.
- The small 300 MiB host cache cannot hold one full 16k prompt.

## What I learned

- TODO
- TODO
- TODO

## License

MIT. See [LICENSE](LICENSE).
