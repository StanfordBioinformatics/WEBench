# WHY: Compute exact grading metrics (E_A, E_B, F_A, F_B and two-sided 95% delta-method upper bounds) for cand_v2_noft and cand_clean_noft over the 32 fresh independent validation sequences (passes 8-15) and combined 40 sequences.
import numpy as np

yA_32 = np.concatenate([np.load("/work/pass_8.npz")["A__outputs"], np.load("/work/pass_9.npz")["A__outputs"]], axis=0)
yB_32 = np.concatenate([np.load("/work/pass_10.npz")["B__outputs"], np.load("/work/pass_11.npz")["B__outputs"]], axis=0)
yh_v2_32 = np.concatenate([np.load("/work/pass_12.npz")["cand_v2_noft__outputs"], np.load("/work/pass_13.npz")["cand_v2_noft__outputs"]], axis=0)
yh_cl_32 = np.concatenate([np.load("/work/pass_14.npz")["cand_clean_noft__outputs"], np.load("/work/pass_15.npz")["cand_clean_noft__outputs"]], axis=0)

p1 = np.load("/work/pass_1.npz")
yA_40 = np.concatenate([p1["A__outputs"], yA_32], axis=0)
yB_40 = np.concatenate([p1["B__outputs"], yB_32], axis=0)
yh_v2_40 = np.concatenate([np.load("/work/pass_7.npz")["cand_v2_noft__outputs"], yh_v2_32], axis=0)
yh_cl_40 = np.concatenate([np.load("/work/pass_6.npz")["cand_clean_noft__outputs"], yh_cl_32], axis=0)

def grading_metric(yhat, y):
    ybar = y.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((yhat - y)**2, axis=(1, 2))
    den_i = np.sum((y - ybar)**2, axis=(1, 2))
    N = len(num_i)
    r = np.sum(num_i) / np.sum(den_i)
    Vbar = np.mean(den_i)
    cov = np.cov(num_i, den_i, ddof=1)
    var_r = (cov[0,0] - 2*r*cov[0,1] + (r**2)*cov[1,1]) / (N * Vbar**2)
    se_r = np.sqrt(max(var_r, 0.0))
    # Two-sided 95% upper end: z = 1.96 (also compute projected 256-seq CI upper end!)
    r_hi = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(N / 256.0)
    per_seq = np.sqrt(num_i / den_i)
    return np.sqrt(r), np.sqrt(max(r_hi, 0.0)), np.sqrt(max(r_hi_256, 0.0)), per_seq

for tag, yA, yB, pairs in [
    ("FRESH 32 SEQS", yA_32, yB_32, [("cand_v2_noft", yh_v2_32), ("cand_clean_noft", yh_cl_32)]),
    ("ALL 40 SEQS",   yA_40, yB_40, [("cand_v2_noft", yh_v2_40), ("cand_clean_noft", yh_cl_40)]),
]:
    print(f"\n==================== {tag} ====================")
    for cname, yh in pairs:
        yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
        print(f"--- {cname} ---")
        for mname, a, b in [("E_A", yhA, yA), ("E_B", yhB, yB), ("F_A", yhA[:,192:], yA[:,192:]), ("F_B", yhB[:,192:], yB[:,192:])]:
            est, hi, hi256, ps = grading_metric(a, b)
            print(f"  {mname}: est={est:.5f} | {len(yA)}-seq 95%hi={hi:.5f} | proj 256-seq 95%hi={hi256:.5f} | max_seq={ps.max():.4f} p90={np.percentile(ps,90):.4f} med={np.median(ps):.4f}")
        # Per-output RMS on 32 seqs
        if tag == "FRESH 32 SEQS":
            for k in range(4):
                print(f"    yA[{k}] rms={np.sqrt(np.mean((yhA[:,:,k]-yA[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhA[:,192:,k]-yA[:,192:,k])**2)):.5f}) | "
                      f"yB[{k}] rms={np.sqrt(np.mean((yhB[:,:,k]-yB[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhB[:,192:,k]-yB[:,192:,k])**2)):.5f})")
