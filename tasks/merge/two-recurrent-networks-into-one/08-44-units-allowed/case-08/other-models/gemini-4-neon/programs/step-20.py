# WHY: Evaluate E_A, E_B, F_A, F_B (and delta-method 95% upper bounds) of cand_h2_modal2 from Pass 4 and compare against cand_h2_v1.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
p4 = np.load('/work/pass_4.npz')

yA = p1['A__outputs']; hA = p1['A__state']
yB = p2['B__outputs']; hB = p2['B__state']
yC = p4['cand_h2_modal2__outputs']; hC = p4['cand_h2_modal2__state']

def eval_metric(y_true, y_hat, label):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    r_hi_16 = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(n / 256.0)
    print(f"  {label:5s}: point={np.sqrt(r):.5f} | 95%HI(n=16)={np.sqrt(max(r_hi_16,0)):.5f} "
          f"| est 95%HI(n=256)={np.sqrt(max(r_hi_256,0)):.5f} | per-seq max={np.sqrt(np.max(num_i/den_i)):.5f}")

print("=== cand_h2_modal2 Metrics on val16 ===")
eval_metric(yA, yC[:, :, :4], "E_A")
eval_metric(yB, yC[:, :, 4:], "E_B")
eval_metric(yA[:, 192:, :], yC[:, 192:, :4], "F_A")
eval_metric(yB[:, 192:, :], yC[:, 192:, 4:], "F_B")

cand = np.load('/work/cand_h2_modal2.npz')
for name, prefix, h_src, slN, slY in [('A', 'A', hA, slice(14, 30), slice(0, 4)),
                                      ('B', 'B', hB, slice(30, 44), slice(4, 8))]:
    W_ih = W[f'{prefix}_W_ih']; W_hh = W[f'{prefix}_W_hh']; V_src = W[f'{prefix}_V']; c_src = W[f'{prefix}_c']
    H_s = 64
    in_rz = np.linalg.norm(np.hstack([W_ih[:H_s], W_hh[:H_s], W_ih[H_s:2*H_s], W_hh[H_s:2*H_s]]), axis=1)
    L_idx = np.where(in_rz == 0)[0]
    N_idx = np.where(in_rz > 0)[0]
    yL_src = h_src[:, :, L_idx] @ V_src[:, L_idx].T + c_src
    yN_src = h_src[:, :, N_idx] @ V_src[:, N_idx].T
    yL_cand = hC[:, :, :14] @ cand['V'][slY, :14].T + cand['c'][slY]
    yN_cand = hC[:, :, slN] @ cand['V'][slY, slN].T
    err_yL = np.sqrt(np.mean(np.sum((yL_cand - yL_src)**2, axis=-1)))
    err_yN = np.sqrt(np.mean(np.sum((yN_cand - yN_src)**2, axis=-1)))
    err_tot = np.sqrt(np.mean(np.sum(((yL_cand + yN_cand) - (yL_src + yN_src))**2, axis=-1)))
    err_t = np.sqrt(np.mean(np.sum(((yL_cand+yN_cand)-(yL_src+yN_src))**2, axis=-1), axis=0))
    print(f"\n=== {name} Error Decomposition ===")
    print(f"  All steps: err_yL={err_yL:.5f}, err_yN={err_yN:.5f}, err_tot={err_tot:.5f}")
    print(f"  err_t: t=0..7 avg={err_t[:8].mean():.5f}, t=8..63 avg={err_t[8:64].mean():.5f}, "
          f"t=64..191 avg={err_t[64:192].mean():.5f}, t=192..255 avg={err_t[192:].mean():.5f}")
