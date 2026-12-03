"""Cooperative forecasting with a communication model in the loop.

Same computation as UnityCRunner._middle_fusion_prediction (onpolicy/runner/shared/unity_runner_cost.py),
except that, for ego j, peer i contributes the feature / current OGM it encoded `age` steps ago (as
selected by the communication model), warped with the pose i had at that step, and peers with no
usable message are left out. Environments are grouped by their set of (peer, age) so that the
fusion stays batched; with every link fresh there is a single group and the result equals the
ideal exchange up to the order in which the VAE samples are drawn.
"""
import numpy as np
import torch

from onpolicy.utils.ogm_util import transform_point_clouds, transform_lidar_to_ogm, shannon_entropy
from predictor.scripts.model import warp_features_translate

from cosim.comm import payload_bytes


def comm_middle_fusion(runner, lidar, vec_obs, batch_size, ogm_obs, ogm_pred_entropy, comm, dones=None):
    N, dev, res = runner.num_agents, runner.device, runner.resolution
    per_agent_ogm, per_agent_ogm_t = [], []
    for agent_id in range(N):
        ax = vec_obs[:, agent_id, :, 2]
        ay = vec_obs[:, agent_id, :, 0]
        a_motion_t2d = np.stack([ax[:, [runner.vis_seq - 1]] - ax, ay[:, [runner.vis_seq - 1]] - ay], axis=-1)
        fl = np.zeros((batch_size, runner.vis_seq, runner.n_points, N))
        fl[:, :, :, agent_id] = lidar[:, agent_id, :]
        fl[:, :, :, agent_id] = transform_point_clouds(fl[:, :, :, agent_id], a_motion_t2d)
        agent_ogm = transform_lidar_to_ogm(fl, map_size=runner.lidar_map_size, resolution=res)
        per_agent_ogm.append(agent_ogm)
        per_agent_ogm_t.append(torch.tensor(agent_ogm, dtype=torch.float32, device=dev))
    with torch.no_grad():
        per_agent_h = [runner.prediction_model.encode_temporal(per_agent_ogm_t[a]) for a in range(N)]

    if comm.payload is None:
        comm.payload = payload_bytes(comm.args.comm_payload, tuple(per_agent_h[0].shape[1:]),
                                     tuple(per_agent_ogm_t[0].shape[-2:]))
        print(f"[cosim] {comm.name} model, message size {comm.payload} B "
              f"({comm.payload * 8 / comm.dt / 1e6:.1f} Mbit/s per robot at one message per step)")

    # pose of every robot now (Unity x, y, z), the runner's (ax, ay) = (Unity z, Unity x)
    pos = vec_obs[:, :, -1, 0:3]
    k = comm.k
    ax_now = vec_obs[:, :, -1, 2].copy()
    ay_now = vec_obs[:, :, -1, 0].copy()
    cur = [per_agent_ogm_t[a][:, -1:] for a in range(N)]
    # epochs as they will be after this exchange's update (a robot done at the previous step respawned)
    comm.history.push(k, per_agent_h, cur, ax_now, ay_now, comm.epoch + comm.pending_done)
    sel = comm.exchange(pos, dones)

    n_samples = max(1, int(getattr(runner.all_args, 'num_pred_samples', 1)))
    for ego_id in range(N):
        ego_xs, ego_ys = ax_now[:, ego_id], ay_now[:, ego_id]
        groups = {}
        for b in range(batch_size):
            key = tuple((i, int(sel[b, ego_id, i])) for i in range(N) if i != ego_id and sel[b, ego_id, i] >= 0
                        and comm.history.get(k - int(sel[b, ego_id, i])) is not None)
            groups.setdefault(key, []).append(b)
        pred = None
        ent = None
        for key, idx in groups.items():
            ib = torch.as_tensor(idx, device=dev)
            warped_h = [per_agent_h[ego_id][ib]]
            warped_x = [cur[ego_id][ib]]
            with torch.no_grad():
                for (i, age) in key:
                    snap = comm.history.get(k - age)
                    tx = torch.tensor((snap["ax"][idx, i] - ego_xs[idx]) / res, dtype=torch.float32, device=dev)
                    ty = torch.tensor((snap["ay"][idx, i] - ego_ys[idx]) / res, dtype=torch.float32, device=dev)
                    warped_h.append(runner.prediction_model.align_feature(snap["h"][i][ib], per_agent_h[ego_id][ib], tx, ty))
                    warped_x.append(warp_features_translate(snap["ogm"][i][ib], tx, ty))
                fused = runner.prediction_model.fuse(torch.stack(warped_h, dim=0))
                fused_x = torch.stack(warped_x, dim=0).amax(dim=0)
                samples = torch.stack([runner.prediction_model.decode_from_fused(fused, fused_x)[0]
                                       for _ in range(n_samples)], dim=0)
                p = samples.mean(dim=0).detach().cpu().numpy()
            if pred is None:
                pred = np.zeros((batch_size,) + p.shape[1:], p.dtype)
            pred[idx] = p
            if runner.uncertainty_type == 'entropy':
                e = (shannon_entropy(samples) / np.log(2)).detach().cpu().numpy()
                if ent is None:
                    ent = np.zeros((batch_size,) + e.shape[1:], e.dtype)
                ent[idx] = e
        ego_ogm_pred = np.concatenate((per_agent_ogm[ego_id][:, -1, None], pred), axis=1)
        if runner.uncertainty_type == 'entropy':
            ent = np.concatenate((np.zeros_like(ent[:, :1]), ent), axis=1)
            ogm_pred_entropy.append(ent)
            ego_ogm_pred = np.stack([ego_ogm_pred, ent], axis=2)
        ogm_obs.append(ego_ogm_pred)
    return sel
