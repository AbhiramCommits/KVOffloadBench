# Runbook

## One GPU: what I ran

An NVIDIA L4 (24 GB) with the `vllm/vllm-openai:v0.36.0` image. Any 24 GB CUDA GPU with vLLM 0.36.0 should do.

```bash
apt-get install -y redis-server
pip install -e ".[gpu]"               # vllm 0.36.0 and lmcache 0.6.0rc2 (0.5.9 fails with this vllm)

kvoffloadbench validate-real          # does reloaded KV give the same tokens?
kvoffloadbench calibrate-real         # prefill and decode speed for the emulator
kvoffloadbench sweep --config configs/sweeps/real_l4.yaml --results results/real
kvoffloadbench sweep --config configs/sweeps/emulated_l4.yaml --results results/emulated_l4
kvoffloadbench compare
```

`mode: real` fails if vLLM or CUDA is missing. It never falls back to the emulator.

For each tier layout the harness starts one `lmcache server`:

| tier in the config | what LMCache uses |
|---|---|
| `dram` | its host memory (L1) |
| `nvme` | files opened with `O_DIRECT`, or NIXL's POSIX backend with `connector: nixl` |
| `remote_tcp` | a Redis server, started on the same host if the endpoint is local |
| `nvmeof_block` | not supported: LMCache has no plain NVMe-oF block backend |

LMCache writes every block to all lower tiers. It does not move blocks down one tier at a time, as the emulator does.

## No GPU: the emulator

```bash
pip install -e ".[dev]"
kvoffloadbench gen-traces --out traces/ --seed 2024
kvoffloadbench validate               # byte checks on every storage tier
kvoffloadbench bench-tiers --config configs/tiers_micro.yaml
kvoffloadbench sweep --config configs/sweeps/main.yaml
kvoffloadbench analyze --results results/
```

## NVMe-oF tier (not tested)

The emulator can use an NVMe-oF block device named in `KVOB_NVMEOF_DEV`. I have not run these steps, because I had no such device. They overwrite the namespace.

### TCP loopback, no RDMA needed

```bash
sudo scripts/setup_nvmeof_tcp.sh
# prints: export KVOB_NVMEOF_DEV=/dev/nvmeXnY
export KVOB_NVMEOF_DEV=/dev/nvme1n1
```

Verify:

```bash
nvme list-subsys
nvme id-ns "$KVOB_NVMEOF_DEV"
kvoffloadbench bench-tiers --config configs/tiers_micro.yaml   # the nvmeof_block rows appear
```

### RDMA/RoCE to a BlueField-3 storage server

On the **storage server** (same commands; replace the IP and backing device):

```bash
sudo modprobe nvmet nvmet-rdma
sudo mkdir -p /sys/kernel/config/nvmet/subsystems/nqn.2026-01.io.kvoffloadbench:storage
echo 1 | sudo tee .../attr_allow_any_host
sudo mkdir -p .../namespaces/1
echo -n /dev/nvme0n1p2 | sudo tee .../namespaces/1/device_path   # dedicated scratch partition
echo 1 | sudo tee .../namespaces/1/enable
sudo mkdir -p /sys/kernel/config/nvmet/ports/1
echo rdma   | sudo tee .../ports/1/addr_trtype
echo 10.0.0.10 | sudo tee .../ports/1/addr_traddr
echo ipv4   | sudo tee .../ports/1/addr_adrfam
echo 4420   | sudo tee .../ports/1/addr_trsvcid
sudo ln -s .../subsystems/nqn.2026-01.io.kvoffloadbench:storage .../ports/1/subsystems/
```

On the **GPU host**:

```bash
sudo modprobe nvme-rdma
sudo nvme connect -t rdma -n nqn.2026-01.io.kvoffloadbench:storage \
    -a 10.0.0.10 -s 4420
export KVOB_NVMEOF_DEV=/dev/nvme2n1
nvme list-subsys
```

RoCEv2 requirements: lossless priority (PFC) on the storage VLAN, ECN enabled,
MTU 9000 end to end. Verify with:

```bash
ibv_devinfo
ib_write_bw -d mlx5_0 -a --report_gbits    # server side first
```

### Teardown

```bash
sudo nvme disconnect -n nqn.2026-01.io.kvoffloadbench:storage
sudo scripts/teardown_nvmeof_tcp.sh
```

## Docker

```bash
docker compose build
docker compose up target prometheus grafana
docker compose up engine              # runs configs/runs/compose.yaml
```

Prometheus is on port 9090 and Grafana on port 3000.

## Measurement definitions

- **TTFT**: arrival timestamp at the harness to the first token event.
- **TPOT**: `(last_token_ts - first_token_ts) / (output_tokens - 1)`.
- **ITL**: consecutive token timestamp differences.
- **Goodput**: requests with `TTFT <= slo.ttft_ms AND TPOT <= slo.tpot_ms`
  (inclusive boundary), reported as req/s and as a fraction of attempted.
- **Prefix-cache hit rate**: on vLLM, prompt tokens served from any cache
  divided by all prompt tokens; in the emulator, KV blocks found divided by
  blocks looked up.
- **Restore bandwidth**: bytes fetched from any tier below the hot tier divided
  by the measured restore time (LMCache's own counters on vLLM, `TieredKVStore.get` in the emulator); the window-average
  rate is reported separately.
- **Warmup**: runs before the measured window; counters are reset afterwards so
  warmup traffic is not in the reported statistics.
