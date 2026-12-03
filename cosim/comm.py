"""Communication models for the cooperative-forecasting exchange of CoopUQ.

Every control step k (Unity clock, 0.2 s) each robot i encodes its feature h_i,k (32x64x64) and
sends it, with its current OGM and pose, to every other robot. A communication model decides, for
each receiver j and sender i, which of i's messages j can use at step k:

    age a = k - m   of the newest message m of i that reached j by  t_k + deadline,
                    provided a <= max_age and i has not respawned since m;   else  -1 (peer dropped).

The runner then fuses, for ego j, its own feature with the peers' features of their selected
steps, each warped with the pose the sender had when it encoded it (cosim/fusion.py).

Models
    perfect  the original code path (all peers, age 0); no object is created
    ns3      ns-3 5G-LENA + Sionna RT, one process per rollout thread (cosim/ns3_bridge.py)
    fixed    constant latency and iid loss (ablations)
    trace    latencies/losses re-sampled from traces recorded by the ns3 model (cheap fallback for
             training; ignores positions and correlation, see docs/cosim.md)

Time: t_k = k * time_step (s) on the Python side, k counts steps since the model was created and
keeps running across episodes. The ns3 model maps it to ns-3 time T0 + t_k.
"""
from __future__ import annotations

import atexit
import glob
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def add_comm_args(parser):
    g = parser.add_argument_group("network co-simulation (cosim/, docs/cosim.md)")
    g.add_argument("--comm_model", type=str, default="perfect", choices=["perfect", "ns3", "fixed", "trace"],
                   help="how the cooperative-forecasting features reach the other robots")
    g.add_argument("--comm_payload", type=str, default="feature_fp32",
                   help="message size: feature_fp32 | feature_fp16 | feature_int8 | ogm | <bytes>. "
                        "Only the size is simulated; the forecaster always uses the full feature")
    g.add_argument("--comm_deadline_ms", type=float, default=150.0,
                   help="a message sent at step k is used at step k only if it arrives within this time; "
                        "later arrivals serve following steps as stale features")
    g.add_argument("--comm_max_age", type=int, default=2,
                   help="oldest usable feature, in control steps; older peers are dropped")
    g.add_argument("--comm_period", type=int, default=1,
                   help="a robot sends every n-th step (staggered by robot index)")
    g.add_argument("--comm_tx_offset_ms", type=float, default=0.0,
                   help="send time after the start of the step (encoding time)")
    g.add_argument("--comm_ue_height", type=float, default=1.0, help="robot antenna height above the floor (m)")
    g.add_argument("--comm_gnb_pos", type=str, default="0,2.5,0",
                   help="gNB position in Unity coordinates x,y(height),z (m)")
    g.add_argument("--comm_ns3_args", type=str, default="",
                   help="extra arguments of coopuq-nr-cosim, e.g. '--bandwidth=40e6 --numerology=2'")
    g.add_argument("--comm_ns3_dir", type=str, default="", help="ns-3 directory (default $NS3_DIR)")
    g.add_argument("--comm_base_port", type=int, default=0,
                   help="TCP control port of the ns-3 process of thread r = base + r (0: any free port)")
    g.add_argument("--comm_scene", type=str, default="",
                   help="Sionna scene XML for every thread (default: the one exported for each thread's build)")
    g.add_argument("--comm_log_dir", type=str, default="",
                   help="write per-step link records, a summary and (ns3) a latency trace here")
    g.add_argument("--comm_trace", type=str, default="", help="trace model: glob of comm_trace_*.npz files")
    g.add_argument("--comm_latency_ms", type=float, default=20.0, help="fixed model: one-way latency")
    g.add_argument("--comm_loss", type=float, default=0.0, help="fixed model: message loss probability")
    g.add_argument("--comm_seed", type=int, default=-1, help="seed of the fixed/trace models (-1: --seed)")
    return parser


def payload_bytes(spec, feat_shape=(32, 64, 64), ogm_shape=(64, 64)):
    """Bytes of one message: feature + current OGM (1 bit/cell) + 32 B of pose/header."""
    c, h, w = feat_shape
    ogm = int(np.prod(ogm_shape)) // 8
    header = 32
    if str(spec).isdigit():
        return int(spec)
    per = {"feature_fp32": 4, "feature_fp16": 2, "feature_int8": 1}
    if spec in per:
        return c * h * w * per[spec] + ogm + header
    if spec == "ogm":
        return ogm + header
    raise ValueError(f"unknown --comm_payload {spec}")


def scene_for_build(build_path, out_root=REPO / "cosim" / "scenes", check=True):
    """Sionna scene of a Unity build; exported on first use, re-exported if the build changed."""
    from cosim.geometry import build_stem, load_geometry_for_build
    stem = build_stem(build_path)
    xml = Path(out_root) / stem / f"{stem}.xml"
    man = xml.with_name("manifest.json")
    if xml.exists() and not check:
        return str(xml)
    geom = load_geometry_for_build(build_path)
    if xml.exists() and man.exists() and json.load(open(man))["geometry_hash"] == geom.geometry_hash():
        return str(xml)
    from cosim.export_scene import export
    print(f"[cosim] exporting the Sionna scene of {build_path} -> {xml.parent}")
    return str(export(geom, xml.parent))


class FeatureHistory:
    """Per-step snapshots of every robot's feature, current OGM, pose and episode epoch."""

    def __init__(self, max_age):
        self.buf = deque(maxlen=max_age + 1)

    def push(self, k, h, ogm, ax, ay, epoch):
        self.buf.append({"k": k, "h": h, "ogm": ogm, "ax": ax, "ay": ay, "epoch": epoch.copy()})

    def get(self, k):
        for s in reversed(self.buf):
            if s["k"] == k:
                return s
        return None


class CommBase:
    name = "base"

    def __init__(self, args, n_envs, n_agents, env_paths=None, tag="eval"):
        self.args = args
        self.n_envs, self.n_agents = n_envs, n_agents
        self.env_paths = env_paths
        self.tag = tag
        self.dt = float(getattr(args, "time_step", 0.2))
        self.deadline = args.comm_deadline_ms / 1000.0
        self.max_age = int(args.comm_max_age)
        self.period = max(1, int(args.comm_period))
        self.tx_offset = args.comm_tx_offset_ms / 1000.0
        self.k = 0
        self.epoch = np.zeros((n_envs, n_agents), np.int64)
        self.pending_done = np.zeros((n_envs, n_agents), bool)
        # rx[b][(src, dst)] -> list of (seq, epoch, t_rx)
        self.rx = [defaultdict(list) for _ in range(n_envs)]
        self.sent = {}       # (b, src, epoch, seq) -> t_send   (for traces)
        self.history = FeatureHistory(self.max_age)
        self.stats = defaultdict(float)
        self.lat = []
        self.log_rows = []
        self.payload = None
        seed = args.comm_seed if getattr(args, "comm_seed", -1) >= 0 else int(getattr(args, "seed", 1))
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ transport (subclasses)
    def transport(self, k, positions_unity, msgs):
        """msgs[b] = list of (src, epoch, seq, nbytes, t_send, dst_list). Return per env a list of
        deliveries (src, dst, epoch, seq, t_rx) with t_rx in [t_k, t_{k+1}) and link info."""
        raise NotImplementedError

    def close(self):
        self.write_summary()

    # ------------------------------------------------------------------ main entry
    def exchange(self, positions_unity, dones=None):
        """positions_unity: (B, N, 3) Unity (x, y, z) of every robot at this step.
        Returns sel (B, N, N): age in steps of the feature of peer i used by ego j, -1 if none."""
        k = self.k
        self.k += 1
        self.epoch += self.pending_done
        self.pending_done = (np.asarray(dones, bool).reshape(self.n_envs, self.n_agents)
                             if dones is not None else np.zeros_like(self.pending_done))
        t_k = k * self.dt
        N = self.n_agents
        msgs = []
        for b in range(self.n_envs):
            mb = []
            for i in range(N):
                if (k + i) % self.period == 0:
                    t_send = t_k + self.tx_offset
                    mb.append((i, int(self.epoch[b, i]), k, self.payload, t_send, [j for j in range(N) if j != i]))
                    self.sent[(b, i, int(self.epoch[b, i]), k)] = t_send
            msgs.append(mb)
        deliveries, info = self.transport(k, positions_unity, msgs)
        for b, dl in enumerate(deliveries):
            for (src, dst, ep, seq, t_rx) in dl:
                self.rx[b][(src, dst)].append((seq, ep, t_rx))
                t_send = self.sent.get((b, src, ep, seq))
                if t_send is not None:
                    self.lat.append(t_rx - t_send)
        sel = np.full((self.n_envs, N, N), -1, np.int64)
        for b in range(self.n_envs):
            for j in range(N):
                sel[b, j, j] = 0
                for i in range(N):
                    if i == j:
                        continue
                    lst = self.rx[b][(i, j)]
                    # forget what can never be used again
                    lst[:] = [x for x in lst if k - x[0] <= self.max_age]
                    best = -1
                    for seq, ep, t_rx in lst:
                        if ep == self.epoch[b, i] and t_rx <= t_k + self.deadline + 1e-9 and seq > best:
                            best = seq
                    if best >= 0:
                        sel[b, j, i] = k - best
        self._account(k, sel, info)
        return sel

    # ------------------------------------------------------------------ bookkeeping
    def _account(self, k, sel, info):
        N = self.n_agents
        off = ~np.eye(N, dtype=bool)[None].repeat(self.n_envs, 0)
        a = sel[off]
        self.stats["links"] += a.size
        self.stats["fresh"] += (a == 0).sum()
        self.stats["stale"] += (a > 0).sum()
        self.stats["dropped"] += (a < 0).sum()
        self.stats["age_sum_steps"] += a[a >= 0].sum()
        self.stats["steps"] += 1
        for key, v in (info or {}).items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                self.stats[key] += float(v)
        if self.args.comm_log_dir:
            self.log_rows.append({"k": k, "sel": sel.tolist(), **{kk: vv for kk, vv in (info or {}).items()
                                                                   if not isinstance(vv, np.ndarray)}})

    def summary(self):
        s = dict(self.stats)
        n = max(s.get("links", 0), 1)
        lat = np.asarray(self.lat) if self.lat else np.zeros(0)
        out = {"model": self.name, "tag": self.tag, "steps": int(s.get("steps", 0)),
               "payload_bytes": self.payload, "deadline_ms": self.deadline * 1e3, "max_age": self.max_age,
               "fresh_frac": s.get("fresh", 0) / n, "stale_frac": s.get("stale", 0) / n,
               "dropped_frac": s.get("dropped", 0) / n,
               "mean_age_steps_used": s.get("age_sum_steps", 0) / max(s.get("fresh", 0) + s.get("stale", 0), 1),
               "latency_ms": {q: float(np.percentile(lat, p) * 1e3) for q, p in
                              (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))} if lat.size else {},
               "delivered_msgs": int(lat.size), "sent_msgs": len(self.sent)}
        for key in ("wall_ms", "raytrace_ms", "n_raytrace"):
            if key in s:
                out[key + "_per_step"] = s[key] / max(s.get("steps", 1), 1)
        return out

    def write_summary(self):
        d = self.args.comm_log_dir
        if not d:
            return
        Path(d).mkdir(parents=True, exist_ok=True)
        json.dump(self.summary(), open(Path(d) / f"comm_summary_{self.tag}.json", "w"), indent=1)
        with open(Path(d) / f"comm_steps_{self.tag}.jsonl", "w") as f:
            for r in self.log_rows:
                f.write(json.dumps(r) + "\n")


class FixedComm(CommBase):
    name = "fixed"

    def transport(self, k, positions_unity, msgs):
        lat = self.args.comm_latency_ms / 1000.0
        out = []
        for mb in msgs:
            dl = []
            for (src, ep, seq, nb, t_send, dsts) in mb:
                for d in dsts:
                    if self.rng.random() >= self.args.comm_loss:
                        dl.append((src, d, ep, seq, t_send + lat))
            out.append(dl)
        return out, {}


class TraceComm(CommBase):
    """Re-samples per-message latencies (inf = lost) recorded by the ns3 model."""
    name = "trace"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        files = sorted(glob.glob(self.args.comm_trace))
        if not files:
            raise FileNotFoundError(f"--comm_trace {self.args.comm_trace} matches no file")
        lats, meta = [], []
        for f in files:
            z = np.load(f, allow_pickle=True)
            lats.append(z["latency_s"])
            meta.append(json.loads(str(z["meta"])))
        self.samples = np.concatenate(lats)
        n_ag = {m.get("num_agents") for m in meta}
        if n_ag != {self.n_agents}:
            print(f"[cosim] warning: trace recorded with {n_ag} robots, running {self.n_agents}")
        print(f"[cosim] trace model: {len(self.samples)} samples from {len(files)} files, "
              f"loss {np.mean(~np.isfinite(self.samples)):.3f}")

    def transport(self, k, positions_unity, msgs):
        out = []
        for mb in msgs:
            dl = []
            for (src, ep, seq, nb, t_send, dsts) in mb:
                for d in dsts:
                    l = self.samples[self.rng.integers(len(self.samples))]
                    if np.isfinite(l):
                        dl.append((src, d, ep, seq, t_send + float(l)))
            out.append(dl)
        return out, {}


class Ns3Comm(CommBase):
    name = "ns3"

    def __init__(self, args, n_envs, n_agents, env_paths=None, tag="eval"):
        super().__init__(args, n_envs, n_agents, env_paths, tag)
        from cosim.ns3_bridge import Ns3Link
        import shlex
        self.ue_h = float(args.comm_ue_height)
        g = [float(x) for x in args.comm_gnb_pos.split(",")]
        gnb_rh = (g[0], g[2], g[1])                 # Unity (x, y, z) -> (X, Y, Z) = (x, z, y)
        extra = [f"--gnbX={gnb_rh[0]}", f"--gnbY={gnb_rh[1]}", f"--gnbZ={gnb_rh[2]}"] + shlex.split(args.comm_ns3_args)
        self.links = []
        self.pending = {}   # (b, src, epoch, seq) -> t_send of messages not yet delivered to all
        log_dir = args.comm_log_dir or None
        t_start = time.time()
        for b in range(n_envs):
            if args.comm_scene:
                scene = args.comm_scene
            elif env_paths:
                scene = scene_for_build(env_paths[b])
            else:
                raise ValueError("--comm_model ns3 needs the Unity build of each thread or --comm_scene")
            port = args.comm_base_port + b + (1000 if tag == "train" else 0) if args.comm_base_port else 0
            self.links.append(Ns3Link(scene, n_agents, rank=b, port=port, step_s=self.dt,
                                      seed=int(getattr(args, "seed", 1)), extra_args=extra,
                                      ns3_dir=args.comm_ns3_dir or None,
                                      log_dir=(Path(log_dir) / tag) if log_dir else None))
            print(f"[cosim] ns-3 thread {b}: scene {scene}, {n_agents} UEs, "
                  f"control port {self.links[-1].ready['port']}")
        print(f"[cosim] {n_envs} ns-3 processes ready in {time.time() - t_start:.1f} s")
        self.trace = []
        atexit.register(self.close)
        self._closed = False

    def transport(self, k, positions_unity, msgs):
        from cosim import frames
        from cosim.ns3_bridge import Message
        pos = np.asarray(positions_unity, float)
        out_msgs = []
        for b, mb in enumerate(msgs):
            link = self.links[b]
            ms = []
            for (src, ep, seq, nb, t_send, dsts) in mb:
                mask = sum(1 << d for d in dsts)
                t_ns = link.t0_ns + int(round(t_send * 1e9))
                ms.append(Message(src, ep & 0xFFFF, seq, nb, t_ns, mask))
                self.pending[(b, src, ep, seq)] = [t_send, set(dsts)]
            out_msgs.append(ms)
        for b, link in enumerate(self.links):
            p = frames.unity_planar_to_rh(pos[b, :, 0], pos[b, :, 2], self.ue_h)
            link.send_step(k, p, out_msgs[b])
        res = [link.recv_step() for link in self.links]
        deliveries = []
        info = {"wall_ms": 0.0, "raytrace_ms": 0.0, "n_raytrace": 0}
        sinr_dl, sinr_ul = [], []
        for b, (link, r) in enumerate(zip(self.links, res)):
            dl = []
            for d in r.deliveries:
                ep = int(self.epoch[b, d.src])
                ep = ep - ((ep - d.epoch) & 0xFFFF)          # undo the 16-bit wrap of the wire format
                t_rx = (d.t_rx_ns - link.t0_ns) / 1e9
                dl.append((d.src, d.dst, ep, d.seq, t_rx))
                key = (b, d.src, ep, d.seq)
                if key in self.pending:
                    self.trace.append(t_rx - self.pending[key][0])
                    self.pending[key][1].discard(d.dst)
                    if not self.pending[key][1]:
                        del self.pending[key]
            deliveries.append(dl)
            info["wall_ms"] = max(info["wall_ms"], r.wall_ms)        # threads run in parallel
            info["raytrace_ms"] += r.raytrace_ms
            info["n_raytrace"] += r.n_raytrace
            sinr_dl += [l.dl_sinr_db for l in r.links]
            sinr_ul += [l.ul_sinr_db for l in r.links]
        # messages that can no longer be used count as lost in the trace
        t_k = k * self.dt
        for key in [key for key, v in self.pending.items() if t_k - v[0] > (self.max_age + 1) * self.dt]:
            self.trace += [np.inf] * len(self.pending[key][1])
            del self.pending[key]
        info["dl_sinr_db"] = float(np.nanmean(sinr_dl)) if np.isfinite(sinr_dl).any() else float("nan")
        info["ul_sinr_db"] = float(np.nanmean(sinr_ul)) if np.isfinite(sinr_ul).any() else float("nan")
        return deliveries, info

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for l in self.links:
            l.close()
        super().close()
        d = self.args.comm_log_dir
        if d and self.trace:
            Path(d).mkdir(parents=True, exist_ok=True)
            meta = {"num_agents": self.n_agents, "payload_bytes": self.payload,
                    "ns3_args": self.args.comm_ns3_args, "gnb_pos": self.args.comm_gnb_pos,
                    "scenes": [str(l.cmdline[1]) for l in self.links], "time_step": self.dt}
            np.savez(Path(d) / f"comm_trace_{self.tag}.npz", latency_s=np.asarray(self.trace, float),
                     meta=json.dumps(meta))


def make_comm(args, n_envs, n_agents, env_paths=None, tag="eval"):
    m = getattr(args, "comm_model", "perfect")
    if m == "perfect":
        return None
    cls = {"ns3": Ns3Comm, "fixed": FixedComm, "trace": TraceComm}[m]
    return cls(args, n_envs, n_agents, env_paths=env_paths, tag=tag)
