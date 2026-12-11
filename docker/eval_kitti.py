#!/usr/bin/env python3
"""Evaluate a PointSLOT run on one KITTI tracking sequence.
Ego-motion: CameraTrajectory.txt (KITTI format) vs. GT camera poses from the
sequence oxts + calib (KITTI devkit convention), rigid (SE3, no scale)
alignment -> ATE RMSE, path length and RPE (1-frame / 10-frame translation).
Objects: test_tracking/<frame>.txt (KITTI object format, location in camera
frame) matched to GT labels of the same frame by 2D box (the demo feeds GT
boxes in mode 4) -> 3D object position error.
Usage: eval_kitti.py <seq_dir> <CameraTrajectory.txt> <test_tracking_dir>"""
import os, sys, glob, json
import numpy as np

seq, traj_f, obj_dir = sys.argv[1:4]

def read_calib(p):
    C = {}
    for line in open(p):
        if ":" in line or line.strip():
            parts = line.replace(":", " ").split()
            if len(parts) > 1:
                C[parts[0]] = np.array([float(x) for x in parts[1:]])
    return C

def to44(v):
    T = np.eye(4); T[:3, :4] = v.reshape(3, 4); return T

def oxts_poses(p):
    rows = np.loadtxt(p)
    er = 6378137.0
    scale = np.cos(rows[0, 0] * np.pi / 180.0)
    Ts = []
    for r in rows:
        lat, lon, alt, roll, pitch, yaw = r[:6]
        t = np.array([scale * lon * np.pi * er / 180.0,
                      scale * er * np.log(np.tan((90.0 + lat) * np.pi / 360.0)), alt])
        cx, sx = np.cos(roll), np.sin(roll); cy, sy = np.cos(pitch), np.sin(pitch); cz, sz = np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        T = np.eye(4); T[:3, :3] = Rz @ Ry @ Rx; T[:3, 3] = t
        Ts.append(T)
    return Ts

C = read_calib(os.path.join(seq, "calib.txt"))
Tr_velo_cam = to44(C["Tr_velo_cam"]); Tr_imu_velo = to44(C["Tr_imu_velo"])
T_imu_cam = np.linalg.inv(Tr_velo_cam @ Tr_imu_velo)
W = [T @ T_imu_cam for T in oxts_poses(os.path.join(seq, "oxts.txt"))]
gt = [np.linalg.inv(W[0]) @ T for T in W]

est_rows = np.loadtxt(traj_f).reshape(-1, 12)
est = [to44(r) for r in est_rows]
n = min(len(est), len(gt))
res = {"frames_gt": len(gt), "frames_est": len(est_rows)}
P = np.array([T[:3, 3] for T in est[:n]]); G = np.array([T[:3, 3] for T in gt[:n]])
# rigid Umeyama (no scale)
mp, mg = P.mean(0), G.mean(0)
U, S, Vt = np.linalg.svd((G - mg).T @ (P - mp))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt; t = mg - R @ mp
err = np.linalg.norm((P @ R.T + t) - G, axis=1)
res["ate_rmse_m"] = float(np.sqrt((err ** 2).mean()))
res["gt_path_m"] = float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum())
res["est_path_m"] = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
for d in (1, 10):
    if n > d:
        e = []
        for i in range(n - d):
            Eg = np.linalg.inv(gt[i]) @ gt[i + d]; Ee = np.linalg.inv(est[i]) @ est[i + d]
            e.append(np.linalg.norm((np.linalg.inv(Eg) @ Ee)[:3, 3]))
        res["rpe_trans_rmse_m_%dfr" % d] = float(np.sqrt(np.mean(np.square(e))))

# objects
labels = {}
for line in open(os.path.join(seq, "label_02.txt")):
    p = line.split()
    if p[2] == "DontCare":
        continue
    labels.setdefault(int(p[0]), []).append((int(p[1]), p[2], np.array(list(map(float, p[6:10]))), np.array(list(map(float, p[13:16])))))
files = sorted(glob.glob(os.path.join(obj_dir, "*.txt")))
nobj, errs, frames_with = 0, [], 0
for f in files:
    fid = int(os.path.basename(f)[:-4])
    lines = [l.split() for l in open(f) if l.strip()]
    if lines:
        frames_with += 1
    for p in lines:
        nobj += 1
        box = np.array(list(map(float, p[4:8]))); loc = np.array(list(map(float, p[11:14])))
        best = None
        for tid, cls, gbox, gloc in labels.get(fid, []):
            d = np.abs(gbox - box).max()
            if best is None or d < best[0]:
                best = (d, gloc)
        if best is not None and best[0] < 2.0:
            errs.append(np.linalg.norm(loc - best[1]))
res["object_files"] = len(files)
res["frames_with_tracked_objects"] = frames_with
res["object_estimates"] = nobj
res["object_estimates_matched_to_gt"] = len(errs)
if errs:
    errs = np.array(errs)
    res["object_pos_err_median_m"] = float(np.median(errs))
    res["object_pos_err_mean_m"] = float(errs.mean())
    res["object_pos_err_lt1m_frac"] = float((errs < 1.0).mean())
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(traj_f)), "eval.json"), "w"), indent=1)
