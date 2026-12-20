"""Streaming reconstruction metrics. Pure numpy.

Poses are camera-to-world 4x4. Ground truth and predictions are aligned
with a Sim(3) fit on camera centres (Umeyama), because streaming models
may output arbitrary scale. Scale error is reported separately so the
alignment cannot hide it.
"""
import numpy as np


def umeyama(src, dst):
    """Return scale, R, t mapping src points onto dst points."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    scale = np.trace(np.diag(D) @ S) / (np.sum(xs ** 2) / len(src))
    t = md - scale * R @ ms
    return scale, R, t


def align_poses(pred, gt):
    """Sim(3)-align predicted c2w poses to GT. Returns aligned poses, scale."""
    scale, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
    out = pred.copy()
    out[:, :3, :3] = R @ pred[:, :3, :3]
    out[:, :3, 3] = scale * (R @ pred[:, :3, 3].T).T + t
    return out, scale


def ate(pred, gt):
    """Absolute trajectory error (RMSE of camera centres) after Sim(3)."""
    aligned, scale = align_poses(pred, gt)
    err = np.linalg.norm(aligned[:, :3, 3] - gt[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(err ** 2))), float(scale)


def _angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def rpe(pred, gt, delta=1):
    """Relative pose error: rotation deg and translation-direction deg."""
    aligned, _ = align_poses(pred, gt)
    rots, dirs = [], []
    for i in range(len(gt) - delta):
        j = i + delta
        Rp = aligned[i, :3, :3].T @ aligned[j, :3, :3]
        Rg = gt[i, :3, :3].T @ gt[j, :3, :3]
        rots.append(_angle(Rp.T @ Rg))
        tp = aligned[j, :3, 3] - aligned[i, :3, 3]
        tg = gt[j, :3, 3] - gt[i, :3, 3]
        if np.linalg.norm(tp) > 1e-9 and np.linalg.norm(tg) > 1e-9:
            c = np.clip(tp @ tg / (np.linalg.norm(tp) * np.linalg.norm(tg)), -1, 1)
            dirs.append(np.degrees(np.arccos(c)))
    return float(np.median(rots)), float(np.median(dirs)) if dirs else float("nan")


def allpairs_auc(pred, gt, thresholds=(1, 3, 5, 10, 30)):
    """Fraction of all frame pairs with rot and trans-direction error < T.

    Abstention is impossible here: every pair counts, so a model cannot
    inflate the score by only posing easy frames.
    """
    aligned, _ = align_poses(pred, gt)
    n = len(gt); errs = []
    for i in range(n):
        for j in range(i + 1, n):
            Rp = aligned[i, :3, :3].T @ aligned[j, :3, :3]
            Rg = gt[i, :3, :3].T @ gt[j, :3, :3]
            rot = _angle(Rp.T @ Rg)
            tp = aligned[j, :3, 3] - aligned[i, :3, 3]
            tg = gt[j, :3, 3] - gt[i, :3, 3]
            if np.linalg.norm(tp) < 1e-9 or np.linalg.norm(tg) < 1e-9:
                errs.append(np.inf); continue
            c = np.clip(tp @ tg / (np.linalg.norm(tp) * np.linalg.norm(tg)), -1, 1)
            errs.append(max(rot, np.degrees(np.arccos(c))))
    errs = np.array(errs)
    return {f"succ@{t}": float(np.mean(errs < t)) for t in thresholds}


def per_frame_uncertainty(depth_conf, n_frames):
    """Reduce a depth-confidence tensor to one uncertainty value per frame.

    Accepts the shapes streaming models commonly emit: (N,), (1, N),
    (N, H, W), (1, N, H, W), (N, 1, H, W) and (1, N, 1, H, W), where N is
    the frame count. Singleton axes are squeezed first; the frame axis must
    then be axis 0. Anything else raises instead of silently returning a
    wrong-length vector (the 19 Dec smoke dropped depth_conf exactly that
    way: a leading batch axis made the old reshape produce length 1).

    Uncertainty is -mean(confidence) over finite pixels, so higher means
    less confident, matching the calibration metric's convention.
    """
    dc = np.asarray(depth_conf, dtype=float)
    squeezed = np.squeeze(dc)
    if squeezed.ndim == 0 or squeezed.shape[0] != n_frames:
        raise ValueError(
            f"depth_conf shape {dc.shape} does not reduce to {n_frames} frames")
    flat = squeezed.reshape(n_frames, -1)
    finite = np.isfinite(flat)
    counts = finite.sum(axis=1)
    if np.any(counts == 0):
        raise ValueError("depth_conf has a frame with no finite values")
    mean_conf = np.where(finite, flat, 0.0).sum(axis=1) / counts
    return -mean_conf


def uncertainty_calibration(uncertainty, pose_err, bins=5):
    """Does predicted uncertainty rank actual error? Spearman + bin means."""
    u = np.asarray(uncertainty, float); e = np.asarray(pose_err, float)
    ok = np.isfinite(u) & np.isfinite(e)
    u, e = u[ok], e[ok]
    if len(u) < 3 or np.all(u == u[0]) or np.all(e == e[0]):
        return {"spearman": None, "bin_mean_err": [], "n": int(len(u)),
                "note": "undefined: too few points or constant input"}
    ru = np.argsort(np.argsort(u)); re = np.argsort(np.argsort(e))
    spearman = float(np.corrcoef(ru, re)[0, 1])
    edges = np.unique(np.quantile(u, np.linspace(0, 1, bins + 1)))
    bin_err = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        m = (u >= lo) & (u <= hi) if k == len(edges) - 2 else (u >= lo) & (u < hi)
        bin_err.append(float(e[m].mean()) if m.any() else None)
    return {"spearman": spearman, "bin_mean_err": bin_err, "n": int(len(u))}


def evaluate(pred, gt, uncertainty=None):
    a, scale = ate(pred, gt)
    rot, direc = rpe(pred, gt)
    out = {"ate_rmse": a, "sim3_scale": scale, "scale_err": abs(scale - 1.0),
           "rpe_rot_deg_med": rot, "rpe_dir_deg_med": direc,
           **allpairs_auc(pred, gt)}
    if uncertainty is not None:
        aligned, _ = align_poses(pred, gt)
        per_frame = np.linalg.norm(aligned[:, :3, 3] - gt[:, :3, 3], axis=1)
        out["uncertainty"] = uncertainty_calibration(uncertainty, per_frame)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 50
    gt = np.tile(np.eye(4), (n, 1, 1))
    gt[:, 0, 3] = np.linspace(0, 5, n)
    gt[:, 1, 3] = np.sin(np.linspace(0, 3, n))
    pred = gt.copy()
    pred[:, :3, 3] = pred[:, :3, 3] * 2.0 + rng.normal(0, 0.01, (n, 3))  # scale 2
    unc = np.abs(rng.normal(0, 1, n))
    import json; print(json.dumps(evaluate(pred, gt, unc), indent=2))
