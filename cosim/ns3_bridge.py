"""Lockstep bridge to the ns-3 scenario cosim/ns3/coopuq-nr-cosim.cc (one ns-3 process per rollout env).

Clocks
    Unity step k (0.2 s, the master clock)  ->  ns-3 time t_k = T0 + k * step_s, T0 = --t0 (UEs attach
    before it). Each :meth:`Ns3Link.step` moves the UEs to the poses of step k at t_k, injects the
    messages created at step k (at t_k + send_offset), runs ns-3 until t_{k+1} and returns what
    arrived in [t_k, t_{k+1}). NR slots (1 ms / 2^mu) live inside ns-3 only; ray tracing happens
    inside ns-3 when a link's end moved more than --rtMoveThreshold. Wall-clock time is reported
    but never used for simulated quantities.

Wire format: see the header of coopuq-nr-cosim.cc (text lines over a localhost TCP socket).
"""
from __future__ import annotations

import glob
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

STEP_S = 0.2   # Unity Fixed Timestep (simulator/ProjectSettings/TimeManager.asset), one ML-Agents step


@dataclass
class Message:
    src: int
    epoch: int
    seq: int
    nbytes: int
    t_send_ns: int
    dst_mask: int          # bit j set: deliver to robot j


@dataclass
class Delivery:
    src: int
    dst: int
    epoch: int
    seq: int
    t_rx_ns: int
    nbytes: int


@dataclass
class LinkStats:
    ue: int
    ul_bytes: int
    dl_bytes: int
    dl_sinr_db: float
    ul_sinr_db: float
    dl_tb: int
    dl_tb_err: int
    ul_tb: int
    ul_tb_err: int
    dl_mcs: float
    ul_mcs: float
    ul_backlog_bytes: int


@dataclass
class StepResult:
    t_now_ns: int
    deliveries: List[Delivery]
    links: List[LinkStats]
    wall_ms: float
    n_raytrace: int
    raytrace_ms: float


def find_ns3_binary(ns3_dir=None):
    ns3_dir = ns3_dir or os.environ.get("NS3_DIR")
    if not ns3_dir:
        raise RuntimeError("NS3_DIR is not set (source <deps>/env.sh, see docs/cosim.md)")
    cands = sorted(glob.glob(os.path.join(ns3_dir, "build", "scratch", "ns3*-coopuq-nr-cosim*")))
    if not cands:
        raise RuntimeError(f"coopuq-nr-cosim is not built in {ns3_dir} (run cosim/install_ns3.sh)")
    return cands[0]


def ns3_env():
    """Environment of the ns-3 process: it embeds the Python of the Sionna venv (pybind11)."""
    env = dict(os.environ)
    py = os.environ.get("COOPUQ_SIONNA_PY")
    if py:
        site = subprocess.run([py, "-c", "import site; print(site.getsitepackages()[0])"],
                              capture_output=True, text=True, check=True).stdout.strip()
        env["PYTHONPATH"] = site
        env.pop("PYTHONHOME", None)
    return env


class Ns3Link:
    """One ns-3 co-simulation process, driven step by step."""

    def __init__(self, scene_xml, num_ues, rank=0, port=0, step_s=STEP_S, t0=0.5, seed=1,
                 extra_args: Sequence[str] = (), ns3_dir=None, log_dir=None, start_timeout=600):
        self.num_ues = num_ues
        self.step_s = step_s
        self.rank = rank
        binary = find_ns3_binary(ns3_dir)
        args = [binary, f"--scene={scene_xml}", f"--numUes={num_ues}", f"--port={port}",
                f"--t0={t0}", f"--seed={seed}", f"--run={rank + 1}"] + list(extra_args)
        self.cmdline = args
        log = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            log = open(Path(log_dir) / f"ns3_rank{rank}.log", "w")
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL,
                                     text=True, env=ns3_env())
        self.ready = self._wait_ready(start_timeout)
        self.t0_ns = int(self.ready["t0_ns"])
        self.sock = socket.create_connection(("127.0.0.1", int(self.ready["port"])), timeout=None)
        self.rf = self.sock.makefile("r")
        # keep draining stdout so that ns-3 never blocks on a full pipe
        threading.Thread(target=self._drain, daemon=True).start()

    def _wait_ready(self, timeout):
        t_end = time.time() + timeout
        lines = []
        while time.time() < t_end:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"ns-3 exited with {self.proc.returncode}: {' '.join(self.cmdline)}\n"
                                       + "".join(lines[-20:]))
                continue
            lines.append(line)
            if line.startswith("COOPUQ_READY"):
                return dict(kv.split("=", 1) for kv in line.split()[1:])
        raise TimeoutError("ns-3 did not become ready")

    def _drain(self):
        for _ in self.proc.stdout:
            pass

    def time_of_step(self, k: int) -> int:
        """ns-3 time (ns) of Unity step k."""
        return self.t0_ns + int(round(k * self.step_s * 1e9))

    def send_step(self, k: int, positions_rh: np.ndarray, messages: Sequence[Message]):
        """Positions (num_ues, 3) in the Sionna/ns-3 frame (metres) at Unity step k."""
        t_end = self.time_of_step(k + 1)
        out = [f"STEP {t_end} {len(positions_rh)} {len(messages)}"]
        for i, p in enumerate(positions_rh):
            out.append(f"U {i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
        for m in messages:
            out.append(f"M {m.src} {m.epoch} {m.seq} {m.nbytes} {m.t_send_ns} {m.dst_mask}")
        out.append("END\n")
        self.sock.sendall("\n".join(out).encode())

    def recv_step(self) -> StepResult:
        head = self.rf.readline().split()
        if not head or head[0] != "OK":
            raise RuntimeError(f"ns-3 (rank {self.rank}) answered {head!r}; exit code {self.proc.poll()}")
        t_now, nd, nu = int(head[1]), int(head[2]), int(head[3])
        wall, nrt, rtms = float(head[4]), int(head[5]), float(head[6])
        dels, links = [], []
        while True:
            line = self.rf.readline()
            if not line:
                raise RuntimeError("ns-3 closed the connection")
            f = line.split()
            if f[0] == "END":
                break
            if f[0] == "D":
                dels.append(Delivery(*map(int, f[1:7])))
            elif f[0] == "L":
                links.append(LinkStats(int(f[1]), int(f[2]), int(f[3]), float(f[4]), float(f[5]),
                                       int(f[6]), int(f[7]), int(f[8]), int(f[9]), float(f[10]),
                                       float(f[11]), int(f[12])))
        return StepResult(t_now, dels, links, wall, nrt, rtms)

    def step(self, k, positions_rh, messages):
        self.send_step(k, positions_rh, messages)
        return self.recv_step()

    def close(self):
        try:
            self.sock.sendall(b"CLOSE\n")
            self.rf.readline()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def step_all(links: Sequence[Ns3Link], k_list, positions, messages):
    """Advance several ns-3 processes in parallel (they are independent processes)."""
    for l, k, p, m in zip(links, k_list, positions, messages):
        l.send_step(k, p, m)
    return [l.recv_step() for l in links]
