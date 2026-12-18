"""
Structural properties of the bidirectional SSD mask used in MicroPathMamba (NumPy only).

The mixer computes  Y = (M * (C B^T)) @ (dt * X)  with  M_ij = exp(-|c_i - c_j|),  c = cumsum(dt * A).
tests/test_ssd_equivalence.py shows this equals a forward + backward selective scan. This file checks
what the manuscript can claim *beyond* that identity, and how it relates to prior work:

  P0  Prior work.  M is the same matrix as the weight-tied special case of Hydra's quasiseparable mixer
      (Hwang et al., NeurIPS 2024) and the LION-S selective mask (Afzal et al., NeurIPS 2025), which build
      it as  tril(exp(segsum)) + triu(exp(segsum)) - I  with CumSum, masking and two triangles.
      -> the *matrix* is not new; the closed form exp(-|c_i - c_j|) and what follows from it is.
  P1  Mask-free and overflow-free.  The usual SSD route exponentiates c_i - c_j before masking; for j > i
      that is positive and overflows (inf * 0 = NaN), so reference code masks with -inf first (Where op).
      exp(-|.|) never has a positive argument: no mask, no Where, every entry in (0, 1].
  P2  M is the correlation matrix of a non-stationary AR(1) process whose coefficients are the scan's own
      decays a_t = exp(dt_t A).  Hence M is symmetric positive definite, det M = prod_t (1 - a_t^2), and
      M^{-1} is tridiagonal with a closed form.
  P3  INT8 makes the mixer local.  Because c is monotone, quantising M with step s sets to zero exactly the
      entries with |c_i - c_j| > ln(2/s), which is the complement of a contiguous band around the diagonal:
      the global bidirectional mixer becomes a data-dependent sliding window. Window width is computable.
  P4  Static ranges.  With dt <= dt_max and |A| <= A_max, every intermediate has a bound known before
      calibration: 0 <= c_i - c_j  in magnitude <= (L-1) dt_max A_max,  M in (0, 1].

Run: python tests/test_ssd_properties.py
"""
import numpy as np

rng = np.random.default_rng(0)
L, N, P = 49, 16, 8
DT_MAX = 0.5


def make(A=None):
    A = -np.exp(rng.normal()) if A is None else A
    dt = DT_MAX / (1 + np.exp(-rng.normal(size=L)))
    return A, dt, (dt * A) @ np.triu(np.ones((L, L)))


# ---------------------------------------------------------------- P0: same matrix as Hydra-tied / LION-S
A, dt, c = make()
M_abs = np.exp(-np.abs(c[:, None] - c[None, :]))
seg = c[:, None] - c[None, :]                         # segsum_ij = sum_{k=j+1}^{i} dt_k A
with np.errstate(over="ignore"):
    fwd = np.tril(np.exp(np.where(np.tril(np.ones((L, L))) > 0, seg, -np.inf)))
    bwd = np.triu(np.exp(np.where(np.triu(np.ones((L, L))) > 0, -seg, -np.inf)))
M_masked = fwd + bwd - np.eye(L)                     # LION-S / tied-Hydra construction
assert np.allclose(M_abs, M_masked, rtol=1e-12, atol=0), "P0 failed"
print("P0  exp(-|c_i-c_j|) equals the masked two-triangle (LION-S / tied Hydra) mask")

# ---------------------------------------------------------------- P1: overflow of the unmasked route
A_big = -16.0                                        # largest |A| at initialisation (A_log = log 16)
_, dt, c = make(A_big)
d32 = (c[:, None] - c[None, :]).astype(np.float32)    # what an FP32 graph would hold
with np.errstate(over="ignore", invalid="ignore"):
    naive32 = np.exp(d32) * np.tril(np.ones((L, L), np.float32))   # exp first, then mask: inf * 0 = NaN
    naive16 = np.exp(d32.astype(np.float16))
naive_bad = np.isnan(naive32).any()
M_abs = np.exp(-np.abs(c[:, None] - c[None, :]))
assert naive_bad and np.isinf(naive16).any(), "expected the unmasked exp to overflow"
assert np.isfinite(M_abs).all() and (M_abs > 0).all() and (M_abs <= 1).all()
print(f"P1  max |c_i-c_j| = {np.ptp(c):.1f}: exp-then-mask overflows (fp32 and fp16); exp(-|.|) stays in (0, 1]")

# ---------------------------------------------------------------- P2: AR(1) correlation structure
A, dt, c = make()
M = np.exp(-np.abs(c[:, None] - c[None, :]))
a = np.exp(dt * A)                                   # per-step decay of the forward scan
rho = a[1:]                                          # exp(-|c_{k+1} - c_k|) = a_{k+1}
assert np.allclose(np.exp(-np.abs(np.diff(c))), rho)
# closed-form tridiagonal inverse of an AR(1) correlation matrix with varying coefficients
Q = np.zeros((L, L))
r2 = rho ** 2
Q[0, 0] = 1 / (1 - r2[0])
Q[-1, -1] = 1 / (1 - r2[-1])
for i in range(1, L - 1):
    Q[i, i] = (1 - r2[i - 1] * r2[i]) / ((1 - r2[i - 1]) * (1 - r2[i]))
for i in range(L - 1):
    Q[i, i + 1] = Q[i + 1, i] = -rho[i] / (1 - r2[i])
assert np.allclose(Q @ M, np.eye(L), atol=1e-8), "P2 inverse failed"
eig = np.linalg.eigvalsh(M)
assert eig.min() > 0, "P2 not positive definite"
assert np.isclose(np.linalg.slogdet(M)[1], np.sum(np.log1p(-r2)))
# corollary: with tied generators (C = B) the whole mixing matrix is PSD (Schur product theorem)
Bm = rng.normal(size=(L, N))
assert np.linalg.eigvalsh(M * (Bm @ Bm.T)).min() > -1e-9
print(f"P2  M is SPD (min eig {eig.min():.2e}), det M = prod(1 - a_t^2), M^-1 tridiagonal (closed form verified)")

# ---------------------------------------------------------------- P3: INT8 quantisation -> local window
scale = 1 / 255                                      # uint8 step for a tensor with range [0, 1]
thr = np.log(2 / scale)                              # round(M / s) == 0  <=>  M < s / 2
dt = DT_MAX / (1 + np.exp(-rng.normal(size=L)))
for A in -np.linspace(1.0, 16.0, 4):                 # the four heads' A at initialisation
    c = (dt * A) @ np.triu(np.ones((L, L)))
    D = np.abs(c[:, None] - c[None, :])
    zero = np.round(np.exp(-D) / scale) == 0
    assert np.array_equal(zero, D > thr)
    for i in range(L):                               # kept entries form one contiguous band per row
        nz = np.flatnonzero(~zero[i])
        assert np.all(np.diff(nz) == 1) and nz[0] <= i <= nz[-1]
    w = (~zero).sum(1)
    print(f"P3  A={A:6.1f}: INT8 zeroes |c_i-c_j| > {thr:.2f}; receptive window min/mean/max = "
          f"{w.min()}/{w.mean():.1f}/{w.max()} of {L} tokens ({zero.mean():.0%} of the mask is exactly 0)")

# ---------------------------------------------------------------- P4: static ranges
bound = (L - 1) * DT_MAX * 16.0
_, dt, c = make(-16.0)
assert np.ptp(c) <= bound
print(f"P4  |c_i - c_j| <= (L-1) dt_max A_max = {bound:.0f} for any input; M in (0, 1] always")
print("PASS: structural properties of the bidirectional SSD mask")
