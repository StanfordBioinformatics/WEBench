# WHY: Compute exact grading metrics (E_A, E_B, F_A, F_B, 32-seq and projected 256-seq 95% delta-method upper bounds, and seq 24 outlier performance) for cand_mem1_noft and cand_mem2_noft vs cand_clean_noft and cand_v2_noft on the 32 fresh sequences.
import numpy as np

yA = np.concatenate([np.load("/work/pass_8.npz")["A__outputs"], np.load("/work/pass_9.npz")["A__outputs"]], axis=0)
yB = np.concatenate([np.load("/work/pass_10.npz")["B__outputs"], np.load("/work/pass_11.npz")["B__outputs"]], axis=0)

models = [
    ("cand_v2_noft",    np.concatenate([np.load("/work/pass_12.npz")["cand_v2_noft__outputs"],    np.load("/work/pass_13.npz")["cand_v2_noft__outputs"]], axis=0)),
    ("cand_clean_noft", np.concatenate([np.load("/work/pass_14.npz")["cand_clean_noft__outputs"], np.load("/work/pass_15.npz")["cand_clean_noft__outputs"]], axis=0)),
    ("cand_mem1_noft",  np.concatenate([np.load("/work/pass_16.npz")["cand_mem1_noft__outputs"],  np.load("/work/pass_17.npz")["cand_mem1_noft__outputs"]], axis=0)),
    ("cand_mem2_noft",  np.concatenate([np.load("/work/pass_18.npz")["cand_mem2_noft__outputs"],  np.load("/work/pass_19.npz")["cand_mem2_noft__outputs"]], axis=0)),
]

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
    r_hi = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(N / 256.0)
    per_seq = np.sqrt(num_i / den_i)
    return np.sqrt(r), np.sqrt(max(r_hi, 0.0)), np.sqrt(max(r_hi_256, 0.0)), per_seq

for cname, yh in models:
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    print(f"\n================ {cname} (32 FRESH SEQS) ================")
    for mname, a, b in [("E_A", yhA, yA), ("E_B", yhB, yB), ("F_A", yhA[:,192:], yA[:,192:]), ("F_B", yhB[:,192:], yB[:,192:])]:
        est, hi32, hi256, ps = grading_metric(a, b)
        print(f"  {mname}: est={est:.5f} | 32-seq 95%hi={hi32:.5f} | proj 256-seq 95%hi={hi256:.5f} | max={ps.max():.4f} p90={np.percentile(ps,90):.4f} med={np.median(ps):.4f}")
    for k in range(4):
        print(f"    yA[{k}] rms={np.sqrt(np.mean((yhA[:,:,k]-yA[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhA[:,192:,k]-yA[:,192:,k])**2)):.5f}) | "
              f"yB[{k}] rms={np.sqrt(np.mean((yhB[:,:,k]-yB[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhB[:,192:,k]-yB[:,192:,k])**2)):.5f})")
