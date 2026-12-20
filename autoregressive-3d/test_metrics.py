"""Local tests for metrics.py. Pure numpy, no GPU or cluster needed.

Run: python3 test_metrics.py
"""
import numpy as np

from metrics import per_frame_uncertainty, uncertainty_calibration

N, H, W = 6, 4, 5
base = np.arange(N * H * W, dtype=float).reshape(N, H, W) / 100.0
expected = -base.reshape(N, -1).mean(axis=1)

# Every shape a streaming model plausibly emits must reduce identically.
for shape in [(N, H, W), (1, N, H, W), (N, 1, H, W), (1, N, 1, H, W)]:
    got = per_frame_uncertainty(base.reshape(shape), N)
    assert got.shape == (N,), shape
    assert np.allclose(got, expected), shape

# Per-frame vector forms.
vec = np.linspace(0.1, 0.6, N)
assert np.allclose(per_frame_uncertainty(vec, N), -vec)
assert np.allclose(per_frame_uncertainty(vec.reshape(1, N), N), -vec)

# Non-finite pixels are excluded, not averaged in as NaN.
with_nan = base.copy()
with_nan[0, 0, 0] = np.nan
got = per_frame_uncertainty(with_nan, N)
assert np.isfinite(got).all()
assert np.allclose(got[1:], expected[1:])

# Wrong frame count must raise, never silently truncate or drop.
for bad in [np.zeros((1, 3, H, W)), np.zeros((N + 1, H, W)), np.zeros(())]:
    try:
        per_frame_uncertainty(bad, N)
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for shape {bad.shape}")

# Calibration: perfectly ranked uncertainty gives Spearman 1; constant
# uncertainty is reported as undefined instead of NaN.
err = np.linspace(0.01, 0.06, N)
cal = uncertainty_calibration(err.copy(), err)
assert cal["spearman"] == 1.0 and cal["n"] == N, cal
cal = uncertainty_calibration(np.ones(N), err)
assert cal["spearman"] is None, cal

print("all metrics tests passed")
