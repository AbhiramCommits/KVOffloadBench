"""Run an ``lmcache server`` whose storage levels match a benchmark tier chain.

LMCache keeps the cache in a separate server process. Host DRAM is its L1;
every other tier is an L2 adapter. L1 writes each chunk to *all* L2 adapters,
and a lookup that misses L1 is served by the first adapter that has the chunk.
That differs from :class:`TieredKVStore`, which moves a block down one tier at
a time when the tier above is full.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from kvoffloadbench.config import TierConfig
from kvoffloadbench.engines.base import EngineUnavailable

log = logging.getLogger(__name__)

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
_EVICTION = {"eviction_policy": "LRU", "trigger_watermark": 0.8, "eviction_ratio": 0.2}

Sample = tuple[str, dict[str, str], float]


def l2_adapters(tiers: list[TierConfig], connector: str, disk_root: Path) -> list[dict[str, Any]]:
    """L2 adapter specs, in lookup order, for every tier below host DRAM."""
    adapters: list[dict[str, Any]] = []
    for tier in tiers:
        capacity_gb = tier.capacity_mib / 1024.0
        if tier.kind == "nvme":
            path = str(disk_root / "l2")
            if connector == "nixl":
                adapters.append(
                    {
                        "type": "nixl_store_dynamic",
                        "backend": "POSIX",
                        "backend_params": {
                            "file_path": path,
                            "use_direct_io": str(tier.direct_io).lower(),
                            "max_capacity_gb": str(capacity_gb),
                        },
                        "persist_enabled": False,
                        "eviction": dict(_EVICTION),
                    }
                )
            else:
                adapters.append(
                    {
                        "type": "fs_native",
                        "base_path": path,
                        "num_workers": tier.queue_depth,
                        "num_read_workers": tier.queue_depth,
                        "use_odirect": tier.direct_io,
                        "max_capacity_gb": capacity_gb,
                        "eviction": dict(_EVICTION),
                    }
                )
        elif tier.kind == "remote_tcp":
            host, _, port = str(tier.endpoint).rpartition(":")
            adapters.append(
                {
                    "type": "resp",
                    "host": host,
                    "port": int(port),
                    "num_workers": tier.queue_depth,
                    "max_capacity_gb": capacity_gb,
                    "eviction": dict(_EVICTION),
                }
            )
        elif tier.kind == "nvmeof_block":
            raise EngineUnavailable("the real engine has no LMCache adapter for 'nvmeof_block'")
    return adapters


def server_command(
    tiers: list[TierConfig],
    connector: str,
    disk_root: Path,
    port: int,
    http_port: int,
    chunk_size: int,
) -> list[str]:
    dram = [t for t in tiers if t.kind == "dram"]
    if not dram:
        raise EngineUnavailable("the real engine needs a 'dram' tier: LMCache's L1 is host memory")
    size = dram[0].capacity_mib / 1024.0
    cmd = ["lmcache", "server", "--host", "localhost", "--port", str(port)]
    cmd += ["--http-port", str(http_port), "--chunk-size", str(chunk_size)]
    # Allocate all of it up front. That flag takes whole numbers and is capped at the size.
    cmd += ["--l1-size-gb", f"{size:g}", "--l1-init-size-gb", str(math.ceil(size))]
    cmd += ["--eviction-policy", "LRU"]
    for adapter in l2_adapters(tiers, connector, disk_root):
        cmd += ["--l2-adapter", json.dumps(adapter)]
    return cmd


def parse_metrics(text: str) -> list[Sample]:
    samples: list[Sample] = []
    for line in text.splitlines():
        match = _SAMPLE.match(line)
        if match is None:
            continue
        name, labels, value = match.groups()
        samples.append((name, dict(_LABEL.findall(labels or "")), float(value)))
    return samples


def total(samples: list[Sample], name: str, **labels: str) -> float:
    """Sum every series called ``name`` whose labels include ``labels``."""
    return sum(
        value
        for sample, have, value in samples
        if sample == name and all(have.get(k) == v for k, v in labels.items())
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, proc: subprocess.Popen[bytes], what: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise EngineUnavailable(f"{what} exited with code {proc.returncode}")
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.25)
    raise EngineUnavailable(f"{what} did not open port {port} within {timeout_s:.0f}s")


class LMCacheServer:
    """One ``lmcache server`` process, plus a local Redis for the remote tier."""

    def __init__(
        self, tiers: list[TierConfig], connector: str, workdir: Path, chunk_size: int = 256
    ) -> None:
        self.tiers = tiers
        self.chunk_size = chunk_size
        self.workdir = workdir.resolve()
        self.port = _free_port()
        self.http_port = _free_port()
        self.command = server_command(
            tiers, connector, self.workdir, self.port, self.http_port, chunk_size
        )
        self._procs: list[subprocess.Popen[bytes]] = []

    def _spawn(self, cmd: list[str], log_name: str) -> subprocess.Popen[bytes]:
        with (self.workdir / log_name).open("wb") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        self._procs.append(proc)
        return proc

    def start(self, timeout_s: float = 120.0) -> None:
        if shutil.which("lmcache") is None:
            raise EngineUnavailable("the 'lmcache' command is not installed")
        shutil.rmtree(self.workdir, ignore_errors=True)
        (self.workdir / "l2").mkdir(parents=True)
        try:
            for tier in self.tiers:
                if tier.kind == "remote_tcp":
                    self._start_redis(int(str(tier.endpoint).rpartition(":")[2]))
            proc = self._spawn(self.command, "lmcache.log")
            _wait_port(self.port, proc, "lmcache server", timeout_s)
            _wait_port(self.http_port, proc, "lmcache server", timeout_s)
        except EngineUnavailable:
            self.stop()
            raise

    def _start_redis(self, port: int) -> None:
        if shutil.which("redis-server") is None:
            raise EngineUnavailable("the remote tier needs 'redis-server' for LMCache's RESP adapter")
        cmd = ["redis-server", "--port", str(port), "--bind", "127.0.0.1"]
        proc = self._spawn([*cmd, "--save", "", "--appendonly", "no"], "redis.log")
        _wait_port(port, proc, "redis-server", 20.0)

    def scrape(self) -> list[Sample]:
        url = f"http://127.0.0.1:{self.http_port}/metrics"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return parse_metrics(resp.read().decode())

    def settled(self, timeout_s: float = 20.0) -> list[Sample]:
        """Scrape until no transfer counter has moved for one second."""

        def moving(samples: list[Sample]) -> list[Sample]:
            # The eviction loop counts its own wake-ups, also when idle.
            return [
                s
                for s in samples
                if s[0].startswith("lmcache_mp_") and s[0].endswith("_total") and "_ticks_" not in s[0]
            ]

        deadline = time.monotonic() + timeout_s
        last = self.scrape()
        while time.monotonic() < deadline:
            time.sleep(1.0)
            now = self.scrape()
            if moving(now) == moving(last):
                return now
            last = now
        log.warning("LMCache counters were still moving after %.0fs", timeout_s)
        return last

    def clear_l1(self) -> None:
        """Drop everything LMCache holds in host memory; L2 keeps its copies."""
        url = f"http://127.0.0.1:{self.http_port}/cache/clear"
        with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=30) as resp:
            body = json.loads(resp.read())
        if body.get("status") != "ok":
            raise RuntimeError(f"LMCache did not clear L1: {body}")

    def stop(self) -> None:
        for proc in reversed(self._procs):
            proc.terminate()
        for proc in reversed(self._procs):
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._procs.clear()
        shutil.rmtree(self.workdir / "l2", ignore_errors=True)
