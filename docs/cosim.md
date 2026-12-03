# Network co-simulation: Unity + ns-3 5G-LENA + Sionna RT

By default CoopUQ shares features between robots **ideally**: every robot gets every peer's
32x64x64 ConvLSTM feature, current OGM and pose of the same step, with no latency or loss
(`UnityCRunner._middle_fusion_prediction`, `onpolicy/runner/shared/unity_runner_cost.py`).
The `cosim/` package replaces that exchange with a communication model. The main one is
ns-3 with the 5G-LENA NR stack, where channels are ray-traced by Sionna RT in the same geometry
as the Unity scene. It works in evaluation (`eval_unity.py`) and in training (`train_unity.py`).
`--comm_model perfect` (the default) leaves the original code path untouched.

```
Unity step k (0.2 s) --poses--> Python runner --STEP/U/M--> ns-3 (one process per rollout thread)
                                    ^                          |  NR UL -> gNB -> core -> edge relay
                                    |                          |  -> core -> gNB -> NR DL, per peer
                                    +----- D (deliveries), L (SINR, MCS, TBs, backlog) <--+
          fusion: for ego j use peer i's newest feature that arrived by t_k + deadline
```

## 1. Install (no root needed)

```bash
bash cosim/install_ns3.sh            # -> ../ns3-cosim-deps/{sionna-env, ns-3.49, env.sh}
source ../ns3-cosim-deps/env.sh      # NS3_DIR, COOPUQ_SIONNA_PY, DRJIT_LIBLLVM_PATH, PATH
```

What it installs (versions were checked when this was written):

| component | version | why |
|---|---|---|
| ns-3 | 3.49 | required by 5G-LENA v5.3. The Sionna RT channel model (`ns3::SionnaRtChannelModel`, `ns3::SionnaRtSpectrumPropagationLossModel`) is in the spectrum module from ns-3.48 on |
| 5G-LENA (`contrib/nr`) | v5.3 | NR stack |
| sionna-rt | 1.2.0, in a Python 3.12 venv | ns-3 embeds this interpreter through pybind11. It is the version the ns-3 docs test with |
| pybind11, cppyy | 2.13.6, latest | ns-3 compiles Sionna support only if they import |

Notes:
* `./ns3 configure` must get `--enable-python-bindings`. Without it ns-3 does not search for the
  Python headers, and the Sionna sources fail with `Python.h: No such file`. The script checks
  `configure.log` for `Sionna-RT support enabled`.
* Without an NVIDIA GPU, Dr.Jit runs Sionna RT on the CPU through LLVM. Set `DRJIT_LIBLLVM_PATH`
  to a `libLLVM.so` (the script finds one with `ldconfig`).
* The RL side needs its own environment, because the ML-Agents pin `numpy==1.23.5` conflicts with
  sionna-rt. A Python 3.10 venv with `mlagents-envs==1.1.0 gym==0.26.2 numpy==1.23.5 torch
  tensorboardX setproctitle scipy lz4 cloudpickle UnityPy` works. UnityPy is only needed to export
  scenes from the builds.
* The scenario source stays in the repository. The installer symlinks it to
  `ns-3.49/scratch/coopuq-nr-cosim.cc`. To rebuild it after editing:
  `cd $NS3_DIR && $COOPUQ_SIONNA_PY ./ns3 build coopuq-nr-cosim`.

## 2. Radio scenes from the Unity geometry

```bash
python -m cosim.export_scene --all-released --all-configs     # -> cosim/scenes/<layout>/{<layout>.xml, *.ply, manifest.json}
python -m cosim.validate_scene [layout ...] [--sionna]       # consistency checks (all exported layouts by default)
```

* **Source of truth:** the scenes are read from the Unity builds themselves
  (`unity_envs/*_Data`, with UnityPy). The exporter walks the active GameObjects of `level0` and
  their enabled, non-trigger colliders, and applies the same world transforms Unity uses. This
  means the RF scene contains exactly what the robots' LiDAR and physics see. Exports from
  `simulator/configs/*.json` (`--config`) replicate `SceneBuilder.cs` and are written as
  `config_<name>`.
* The released builds differ from the JSON configs. Their walls and obstacles are 2.0 m tall
  (configs: 1.4 m). `iid_1` (and `ood_1_faster/denser`) is a furnished office with 199 box and 64
  mesh colliders, while `id_1.json` only approximates it with boxes (raster IoU 0.55). `ood_k_faster`
  and `ood_k_denser` have the same geometry as `iid_k` (same geometry hash), and the
  `--all-released` export writes them separately.
* `manifest.json` holds the geometry hash (SHA-256 of the rounded per-object AABBs). At start-up,
  `cosim.comm.scene_for_build` recomputes the hash from the build and re-exports the scene if it
  changed, so the RF scene cannot drift from the build.
* **Coordinate transform** (only in `cosim/frames.py`): Unity is left-handed with y up; Sionna,
  Mitsuba and ns-3 are right-handed with z up. The transform is `(X, Y, Z) = (x_u, z_u, y_u)`,
  in metres, with the origin at the room centre in both. It is a reflection (det = -1), so the
  exporter reverses triangle winding. The heading maps as `azimuth = 90 deg - yaw_u`. A robot at
  Unity `(x, 0.3, z)` becomes the ns-3 UE at `(x, z, --comm_ue_height)`. `--comm_gnb_pos` is
  given in Unity coordinates `x,height,z`.
* **Materials** (`cosim/materials.py`, ITU-R P.2040 materials in Sionna RT 1.2): the floor is
  `concrete` and the walls are `concrete`, or `brick` where the Unity material is brick. Furniture
  is mapped by object and material name with regular expressions: desks, tables, cabinets and doors
  are `wood`, monitors and metal parts are `metal`, windows are `glass`, and so on. Thin free-standing
  obstacles (< 0.15 m) are `plasterboard`, other boxes and cylinders are `wood`. Each object gets a
  slab thickness equal to its smallest extent (0.01–0.3 m). To override the mapping, use
  `--material-map my_map.json`. The exporter checks that every material is defined at the carrier
  (`--frequency`, default 3.5 GHz; for example `brick` and `plywood` are only defined from 1 to 40 GHz).
* **What is not in the RF scene:** pedestrians and robot bodies, so there is no human or robot
  blockage, and ceilings (the builds have none active). The scenes are static.
* **Validation** (`cosim.validate_scene`). These checks were run on all 20 exports:
  * PLY vertices against the manifest, and the frame transform of every box: max error ≤ 5e-5 m.
  * Hash consistency between the build and the scene.
  * Config against build: one-to-one box match, corner error ≤ 1 mm, except the heights and
    `iid_1` noted above.
  * IoU against the 2D layouts in `onpolicy/scripts/layouts.json`: 0.979–0.999.
  * `--sionna`: line of sight from an independent ray/triangle test in Unity coordinates compared
    with Sionna `PathSolver(max_depth=0)` on the exported scene. Agreement was 100% on 40 random
    pairs in each of `iid_1`, `iid_2` and `ood_rooms`.

## 3. The ns-3 scenario (`cosim/ns3/coopuq-nr-cosim.cc`)

* **Topology: NR Uu (robots are UEs of one gNB) plus an edge relay behind the core.** Each robot
  message goes up once (UL) and is forwarded by the relay to the N-1 peers (DL, unicast). I did not
  use sidelink because mainline 5G-LENA v5.3 has no NR sidelink stack. NR V2X sidelink only exists
  in separate CTTC release branches that do not build with ns-3.49 and do not integrate the Sionna
  model. The ns-3 Sionna model also targets gNB–UE links.
* **Channel:** `ns3::SionnaRtSpectrumPropagationLossModel` with my subclass
  `ns3::CoopUqSionnaRtChannelModel`, which differs from the upstream model in two ways:
  1. It keeps the Sionna scene loaded. Upstream re-parses the XML for each link computation.
  2. It recomputes a link's paths when one of its ends moved more than `--rtMoveThreshold`
     (0.05 m). Upstream recomputes on a fixed timer (`UpdatePeriod`, where 0 means never).
  The Sionna CIR already contains the path gain, so no other path-loss model is added. UE–UE
  links are filtered out.
* **Defaults** (all are CLI options, passed with `--comm_ns3_args="..."`):

| option | default | note |
|---|---|---|
| `--frequency` / `--bandwidth` | 3.5e9 / 100e6 | n78-like |
| `--numerology` | 1 | SCS 30 kHz, slot 0.5 ms, **one 0.2 s step = 400 slots** |
| `--tddPattern` | `DL\|DL\|DL\|F\|UL\|` | |
| `--gnbTxPower` / `--ueTxPower` | 30 / 23 dBm | |
| `--gnbRows`x`--gnbCols` | 2x2 isotropic UPA | UE: 1x1. Beamforming: direct-path |
| `--scheduler` | `ns3::NrMacSchedulerOfdmaPF` | |
| `--rlc` | AM | sets `QosFlowToRlcMapping`, because nr's default is `RlcSmAlways`, which carries no data. The RLC TX buffer is unlimited |
| `--maxDepth`, `--specular`, `--refraction`, `--diffuse`, `--diffraction` | 2, on, on, off, off | Sionna PathSolver |
| `--relayDelayMs` | 0.5 | one way, PGW to relay |
| `--fragSize` | 1400 B | per UDP fragment, including a 24 B header |
| `--t0` | 0.5 s | ns-3 time of Unity step 0. The UEs attach before it |

## 4. Timing: four clocks, kept apart

| clock | unit | where |
|---|---|---|
| Unity control step k | 0.2 s (Fixed Timestep, `DecisionPeriod 1`) | master clock. Python steps Unity, then ns-3 |
| ns-3 simulated time | ns. NR slot = 1 ms / 2^mu | `t_k = T0 + 0.2 k`. It keeps running across episodes |
| Sionna re-trace epochs | events | when a robot moved > `rtMoveThreshold`. At 1 m/s a robot moves 0.2 m per step, so a moving robot is re-traced every step |
| wall clock | s | reported (`wall_ms`, `raytrace_ms`) but never used for simulated quantities |

Each step k, in `cosim/fusion.py` and `cosim/comm.py`:

1. Every robot encodes h_i,k. The runner stores (h, current OGM, pose, epoch) of step k in a
   history of `max_age + 1` steps.
2. The poses of step k are sent to ns-3. The UEs are moved at `t_k`. Each robot's message (size
   from `--comm_payload`) is injected at `t_k + --comm_tx_offset_ms`. ns-3 runs until `t_{k+1}`.
3. ns-3 returns the messages that were fully received (all fragments) in `[t_k, t_{k+1})`.
4. For ego j and peer i, the runner uses the newest message of i that reached j by
   `t_k + --comm_deadline_ms` (default 150 ms). The age is `k - seq`. If the age is greater than
   `--comm_max_age` (default 2 steps), or i respawned after sending, peer i is dropped for this
   step. A stale feature is warped with the **pose i had when it encoded it**, which is stored in
   the history, not with i's current pose.
5. Every robot that is `done` starts a new epoch. Its older messages are ignored by the others.

With an ideal link (`--comm_model fixed --comm_latency_ms 0`), the fused forecast is bit-identical
to the perfect path. I checked this on synthetic inputs, with a max abs difference of 0.0.

Payload sizes (`--comm_payload`):

| payload | bytes | Mbit/s per sender at 5 Hz |
|---|---|---|
| `feature_fp32` | 524,832 | 21.0 |
| `feature_fp16` | 262,688 | 10.5 |
| `feature_int8` | 131,616 | 5.3 |
| `ogm` | 544 | 0.02 |

Each size includes a 1-bit-per-cell OGM and a 32 B pose/header. Only the size is simulated: the
forecaster still uses the full-precision feature, so quantization error is not modelled. The relay
sends every message N-1 times on the DL, so the DL load is N(N-1) × 21 Mbit/s for fp32: 126 Mbit/s
for 3 robots, 420 for 5 and 1890 for 10.

## 5. Running

Evaluation (any of the existing commands, plus the comm flags; `onpolicy/scripts/eval.sh` passes
`EXTRA` through):

```bash
source ../ns3-cosim-deps/env.sh
EXTRA='--comm_model ns3 --comm_log_dir results/comm/iid_ns3' bash onpolicy/scripts/eval.sh ...
# or directly
python onpolicy/scripts/eval/eval_unity.py <usual args> --comm_model ns3 \
    --comm_gnb_pos 0,2.5,0 --comm_payload feature_fp16 --comm_deadline_ms 150 --comm_max_age 2 \
    --comm_ns3_args="--bandwidth=40e6 --numerology=2" --comm_log_dir results/comm/run1
```

Training (new entry point, using the same arguments as evaluation plus `--num_env_steps`, etc.):

```bash
python onpolicy/scripts/train/train_unity.py --env_name unity --scenario_name 3_scenes \
  --algorithm_name rmappo --experiment_name ft_ns3 --seed 1 --num_agents 3 \
  --n_rollout_threads 3 --episode_length 200 --num_env_steps 2000000 --use_centralized_V \
  --unity_env_dir unity_envs --base_port 19306 --ego_vec_size 6 --other_vec_size 12 --human_num 7 \
  --resolution 0.1 --lidar_map_size 64 --use_prediction --uncertainty_type entropy \
  --num_pred_samples 8 --prediction_checkpoint_path predictor/checkpoints/ogm_forecaster.pth \
  --constrained --center_radius 5 --occupied_probability_threshold 0.5 --uq_threshold 0.3 \
  --discomfort_factor 1 --occ_cost_weight 0.5 --entropy_cost_weight 0.5 --cost_horizon 3 \
  --comm_model trace --comm_trace 'results/comm/*/comm_trace_*.npz'
```

* **Threads and ports:** each rollout thread (and each evaluation thread) gets its own ns-3
  process, scene and RNG run (`--run = rank + 1`). By default each process takes a free ephemeral
  control port. With `--comm_base_port P`, evaluation thread r uses port P + r and training thread r
  uses P + 1000 + r.
* **Episode resets:** robots that are `done` get a new epoch. ns-3 is not restarted, and its time
  continues. Robots are teleported in ns-3 at the next step.
* **Outputs** in `--comm_log_dir`:
  * `comm_summary_<tag>.json`: fresh, stale and dropped fractions, mean age used, latency
    percentiles, wall and ray-tracing time per step.
  * `comm_steps_<tag>.jsonl`: per step, the (B, N, N) age matrix and the mean SINR.
  * `comm_trace_<tag>.npz`: per-message latencies, with lost messages as inf, for `--comm_model trace`.
  * `<tag>/ns3_rank*.log`: ns-3 stderr.
* **Other models:**
  * `fixed` (`--comm_latency_ms`, `--comm_loss`) for ablations.
  * `trace` resamples latencies recorded by ns-3. It is cheap enough for training, but it ignores
    positions and the correlation between links and steps.

## 6. Cost and limits (measured on a 12-core CPU, no GPU)

* **ns-3 step cost, 3 robots, fp32:** about 0.65–0.95 s wall per 0.2 s step in `iid_2`
  (14 boxes), of which about 0.5 s is Sionna RT on CPU/LLVM. The 2-thread evaluation with
  `iid_1` (furnished, 263 colliders) and `iid_2` averaged about 2.6 s per step.
  * A 200-step episode therefore takes minutes.
  * Use `ns3` for evaluation, and record traces with it.
  * For training, use `trace` or `fixed`. Training at millions of steps with live ns-3 is not
    practical on this machine.
* **Results at the defaults (3 robots, fp32, 100 MHz, mu = 1):** every message arrived in
  117–125 ms, so 100% of peers were fresh with a 150 ms deadline.
  * The UL is the bottleneck, because only about 1 slot in 5 is UL in the TDD pattern.
  * At 20 MHz, queues grow without bound (latency 1.7–2.8 s) and all peers are dropped.
  * SINR in a single-cell room of this size is 50–85 dB, so the MCS saturates at 28 and only
    capacity, not link quality, limits delivery.
* **Not modelled:**
  * Human and robot blockage in the RF scene.
  * Inter-cell interference.
  * Quantization error of the compressed payloads.
  * Doppler, in practice. The upstream model appears to store Sionna's angles (radians) and then
    apply a degree-to-radian conversion to them. This is my reading of the source and was not
    tested. The subclass stores degrees, as the 3GPP channel matrix code expects. Within one
    0.2 s step the UEs do not move in ns-3, so Doppler is 0 either way.
