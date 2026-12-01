# WHY: Compute exact grading metrics (E_A, E_B, F_A, F_B with delta-method 95% upper bounds) and per-output/per-subsystem error diagnostics for cand_bt12 and cand_h2ft12 from pass_2.npz vs pass_1.npz.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")

yA = p1["A__outputs"] # (8, 256, 4)
yB = p1["B__outputs"]
hA = p1["A__state"]
hB = p1["B__state"]

SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]

def grading_metric(yhat, y):
    # ybar is mean over all sequences and steps
    ybar = y.mean(axis=(0, 1), keepdims=True)
    # per-sequence sums of numerator and denominator
    num_i = np.sum((yhat - y)**2, axis=(1, 2)) # (N,)
    den_i = np.sum((y - ybar)**2, axis=(1, 2))  # (N,)
    N = len(num_i)
    r = np.sum(num_i) / np.sum(den_i)
    # Delta method for ratio R = mean(U)/mean(V):
    # Var(R) approx (1 / (N * Vbar^2)) * (s_U^2 - 2 R s_UV + R^2 s_V^2)
    Ubar, Vbar = np.mean(num_i), np.mean(den_i)
    cov = np.cov(num_i, den_i, ddof=1)
    var_r = (cov[0,0] - 2*r*cov[0,1] + (r**2)*cov[1,1]) / (N * Vbar**2)
    se_r = np.sqrt(max(var_r, 0.0))
    # Two-sided 95% interval: z = 1.96 (or t_{N-1, 0.975})
    r_hi_z = r + 1.959964 * se_r
    return np.sqrt(r), np.sqrt(max(r_hi_z, 0.0)), np.sqrt(num_i / den_i)

for cname in ["cand_bt12", "cand_h2ft12"]:
    yh = p2[cname + "__outputs"]
    hh = p2[cname + "__state"]
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    EA, EA_hi, EA_seq = grading_metric(yhA, yA)
    EB, EB_hi, EB_seq = grading_metric(yhB, yB)
    FA, FA_hi, FA_seq = grading_metric(yhA[:, 192:], yA[:, 192:])
    FB, FB_hi, FB_seq = grading_metric(yhB[:, 192:], yB[:, 192:])
    print(f"\n================ {cname} ================")
    print(f"  E_A = {EA:.5f} (8-seq 95%hi={EA_hi:.5f}) | per-seq={np.round(EA_seq, 4)}")
    print(f"  E_B = {EB:.5f} (8-seq 95%hi={EB_hi:.5f}) | per-seq={np.round(EB_seq, 4)}")
    print(f"  F_A = {FA:.5f} (8-seq 95%hi={FA_hi:.5f}) | per-seq={np.round(FA_seq, 4)}")
    print(f"  F_B = {FB:.5f} (8-seq 95%hi={FB_hi:.5f}) | per-seq={np.round(FB_seq, 4)}")

    # Per-output MSE contribution (as fraction of total den!)
    denA = np.sum((yA - yA.mean(axis=(0,1), keepdims=True))**2)
    denB = np.sum((yB - yB.mean(axis=(0,1), keepdims=True))**2)
    denAq = np.sum((yA[:,192:] - yA[:,192:].mean(axis=(0,1), keepdims=True))**2)
    denBq = np.sum((yB[:,192:] - yB[:,192:].mean(axis=(0,1), keepdims=True))**2)
    print("  Per-output RMS error (all / Q4) & share of E^2:")
    for k in range(4):
        e_all = np.sqrt(np.mean((yhA[:,:,k] - yA[:,:,k])**2))
        e_q4  = np.sqrt(np.mean((yhA[:,192:,k] - yA[:,192:,k])**2))
        sh_all = np.sum((yhA[:,:,k] - yA[:,:,k])**2) / denA
        sh_q4  = np.sum((yhA[:,192:,k] - yA[:,192:,k])**2) / denAq
        print(f"    yA[{k}]: rms={e_all:.5f} (Q4={e_q4:.5f}) | contrib to E_A^2={sh_all:.6f} (sqrt={np.sqrt(sh_all):.4f}), F_A^2={sh_q4:.6f} (sqrt={np.sqrt(sh_q4):.4f})")
    for k in range(4):
        e_all = np.sqrt(np.mean((yhB[:,:,k] - yB[:,:,k])**2))
        e_q4  = np.sqrt(np.mean((yhB[:,192:,k] - yB[:,192:,k])**2))
        sh_all = np.sum((yhB[:,:,k] - yB[:,:,k])**2) / denB
        sh_q4  = np.sum((yhB[:,192:,k] - yB[:,192:,k])**2) / denBq
        print(f"    yB[{k}]: rms={e_all:.5f} (Q4={e_q4:.5f}) | contrib to E_B^2={sh_all:.6f} (sqrt={np.sqrt(sh_all):.4f}), F_B^2={sh_q4:.6f} (sqrt={np.sqrt(sh_q4):.4f})")

    # Check S_A and S_B state tracking errors!
    hSA_true, hSA_hat = hA[:, :, SA], hh[:, :, 12:28]
    hSB_true, hSB_hat = hB[:, :, SB], hh[:, :, 28:44]
    print(f"  State tracking RMS: h_SA err={np.sqrt(np.mean((hSA_hat-hSA_true)**2)):.5f} (Q4={np.sqrt(np.mean((hSA_hat[:,192:]-hSA_true[:,192:])**2)):.5f}), "
          f"h_SB err={np.sqrt(np.mean((hSB_hat-hSB_true)**2)):.5f} (Q4={np.sqrt(np.mean((hSB_hat[:,192:]-hSB_true[:,192:])**2)):.5f})")
    print(f"  L12 state max|h|={np.abs(hh[:,:,:12]).max():.3e}, rms|h|={np.sqrt(np.mean(hh[:,:,:12]**2)):.3e}")
    # Also check error over time buckets: t=0..15, 16..63, 64..127, 128..191, 192..255
    for label, sl in [("t=0..15", slice(0,16)), ("t=16..63", slice(16,64)), ("t=64..127", slice(64,128)), ("t=128..191", slice(128,192)), ("t=192..255", slice(192,256))]:
        ra = np.sqrt(np.mean((yhA[:,sl] - yA[:,sl])**2))
        rb = np.sqrt(np.mean((yhB[:,sl] - yB[:,sl])**2))
        print(f"    {label:10s}: RMS_err(A)={ra:.5f}, RMS_err(B)={rb:.5f}")
