# WHY: Evaluate E_A, E_B, F_A, F_B (and delta-method 95% upper bounds) of cand_h2_v1 from EXECUTE passes 1-3 and diagnose error sources across outputs and L vs N blocks.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
p3 = np.load('/work/pass_3.npz')

yA = p1['A__outputs']            # (16, 256, 4)
hA = p1['A__state']              # (16, 256, 64)
yB = p2['B__outputs']            # (16, 256, 4)
hB = p2['B__state']              # (16, 256, 64)
yC = p3['cand_h2_v1__outputs']   # (16, 256, 8)
hC = p3['cand_h2_v1__state']     # (16, 256, 44)

def eval_metric(y_true, y_hat, label):
    # Per-sequence sums of numerator and denominator!
    # ybar is mean over ALL sequences and steps
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))   # (n,)
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))    # (n,)
    n = len(num_i)
    m_num = num_i.mean()
    m_den = den_i.mean()
    r = m_num / m_den
    # Delta method for ratio R = mean(X) / mean(Y):
    # Var(R) = (1/n) * (Var(X)/mY^2 + mX^2 Var(Y)/mY^4 - 2 mX Cov(X,Y)/mY^3)
    # Equivalently Var( (X - r Y) / mY ) / n!
    z = (num_i - r * den_i) / m_den
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    r_hi_16 = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(n / 256.0)
    print(f"  {label:5s}: point={np.sqrt(r):.5f} | 95%HI(n=16)={np.sqrt(max(r_hi_16,0)):.5f} "
          f"| est 95%HI(n=256)={np.sqrt(max(r_hi_256,0)):.5f} | per-seq max={np.sqrt(np.max(num_i/den_i)):.5f}")
    return np.sqrt(r)

print("=== cand_h2_v1 Metrics on val16 ===")
eval_metric(yA, yC[:, :, :4], "E_A")
eval_metric(yB, yC[:, :, 4:], "E_B")
eval_metric(yA[:, 192:, :], yC[:, 192:, :4], "F_A")
eval_metric(yB[:, 192:, :], yC[:, 192:, 4:], "F_B")

# Per-output breakdown!
print("\n=== Per-output RMS error vs std ===")
for name, yt, yh in [('A', yA, yC[:, :, :4]), ('B', yB, yC[:, :, 4:])]:
    for k in range(4):
        err_all = np.sqrt(np.mean((yh[:,:,k] - yt[:,:,k])**2))
        std_all = np.std(yt[:,:,k])
        err_f = np.sqrt(np.mean((yh[:,192:,k] - yt[:,192:,k])**2))
        std_f = np.std(yt[:,192:,k])
        print(f"  {name} out {k}: all err={err_all:.5f} / std={std_all:.4f} (rel={err_all/std_all:.5f}) | "
              f"Q4 err={err_f:.5f} / std={std_f:.4f} (rel={err_f/std_f:.5f})")

# Decompose output error into L-contribution vs N-contribution!
cand = np.load('/work/cand_h2_v1.npz')
for name, prefix, h_src, slN, slY in [('A', 'A', hA, slice(14, 30), slice(0, 4)),
                                      ('B', 'B', hB, slice(30, 44), slice(4, 8))]:
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']; V_src = W[f'{prefix}_V']; c_src = W[f'{prefix}_c']
    H_s = 64
    in_rz = np.linalg.norm(np.hstack([W_ih[:H_s], W_hh[:H_s], W_ih[H_s:2*H_s], W_hh[H_s:2*H_s]]), axis=1)
    L_idx = np.where(in_rz == 0)[0]
    N_idx = np.where(in_rz > 0)[0]

    # Source output decomposition: y_L = h_src[..., L] @ V_src[:, L].T + c_src, y_N = h_src[..., N] @ V_src[:, N].T
    yL_src = h_src[:, :, L_idx] @ V_src[:, L_idx].T + c_src
    yN_src = h_src[:, :, N_idx] @ V_src[:, N_idx].T

    yL_cand = hC[:, :, :14] @ cand['V'][slY, :14].T + cand['c'][slY]
    yN_cand = hC[:, :, slN] @ cand['V'][slY, slN].T

    err_yL = np.sqrt(np.mean(np.sum((yL_cand - yL_src)**2, axis=-1)))
    err_yN = np.sqrt(np.mean(np.sum((yN_cand - yN_src)**2, axis=-1)))
    err_tot = np.sqrt(np.mean(np.sum(((yL_cand + yN_cand) - (yL_src + yN_src))**2, axis=-1)))
    err_yL_q4 = np.sqrt(np.mean(np.sum((yL_cand[:,192:] - yL_src[:,192:])**2, axis=-1)))
    err_yN_q4 = np.sqrt(np.mean(np.sum((yN_cand[:,192:] - yN_src[:,192:])**2, axis=-1)))

    # Also check state error on N_idx directly!
    hN_err = np.sqrt(np.mean((hC[:, :, slN] - h_src[:, :, N_idx])**2, axis=(0, 1)))
    hN_std = np.std(h_src[:, :, N_idx], axis=(0, 1))
    print(f"\n=== {name} Error Decomposition (L vs N) ===")
    print(f"  All steps: err_yL={err_yL:.5f}, err_yN={err_yN:.5f}, err_tot={err_tot:.5f}")
    print(f"  Q4 steps : err_yL={err_yL_q4:.5f}, err_yN={err_yN_q4:.5f}")
    print(f"  N_state RMS err per unit: max={hN_err.max():.5f}, median={np.median(hN_err):.5f} (std median={np.median(hN_std):.4f})")
    print(f"  N_state Q4 RMS err max={np.sqrt(np.mean((hC[:,192:,slN] - h_src[:,192:,N_idx])**2, axis=(0,1))).max():.5f}")

    # Check if L_src stayed inside the 15-dim controllable subspace (verify nonlinearity of source L!)
    # Check max |h_src[:, :, L_idx]| and max |hC[:, :, :14]|
    print(f"  max |h_src_L| = {np.abs(h_src[:, :, L_idx]).max():.5f}, max |hC_L| = {np.abs(hC[:, :, :14]).max():.5e}")
    # Check error vs time step t (early vs mid vs late!)
    err_t = np.sqrt(np.mean(np.sum(((yL_cand+yN_cand)-(yL_src+yN_src))**2, axis=-1), axis=0))
    print(f"  err_t: t=0..7 avg={err_t[:8].mean():.5f}, t=8..63 avg={err_t[8:64].mean():.5f}, "
          f"t=64..191 avg={err_t[64:192].mean():.5f}, t=192..255 avg={err_t[192:].mean():.5f}")
