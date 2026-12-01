# WHY: Compute exact grading metrics (E_A, E_B, F_A, F_B and two-sided 95% delta-method upper bounds) for /work/answer.npz on the 64 unseen held-out test sequences (passes 28-39) and combined 96 sequences.
import numpy as np

yA_64 = np.concatenate([np.load(f"/work/pass_{p}.npz")["A__outputs"] for p in [28, 29, 30, 31]], axis=0)
yB_64 = np.concatenate([np.load(f"/work/pass_{p}.npz")["B__outputs"] for p in [32, 33, 34, 35]], axis=0)
yh_64 = np.concatenate([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in [36, 37, 38, 39]], axis=0)

assert np.all(np.isfinite(yh_64)), "Non-finite outputs detected!"

yA_32 = np.concatenate([np.load("/work/pass_8.npz")["A__outputs"], np.load("/work/pass_9.npz")["A__outputs"]], axis=0)
yB_32 = np.concatenate([np.load("/work/pass_10.npz")["B__outputs"], np.load("/work/pass_11.npz")["B__outputs"]], axis=0)
yh_32 = np.concatenate([np.load("/work/pass_24.npz")["cand_final1__outputs"], np.load("/work/pass_25.npz")["cand_final1__outputs"]], axis=0)

yA_96 = np.concatenate([yA_32, yA_64], axis=0)
yB_96 = np.concatenate([yB_32, yB_64], axis=0)
yh_96 = np.concatenate([yh_32, yh_64], axis=0)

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

for tag, yA, yB, yh in [("HELD-OUT 64 SEQS (UNSEEN)", yA_64, yB_64, yh_64), ("COMBINED 96 SEQS (VAL32+TEST64)", yA_96, yB_96, yh_96)]:
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    print(f"\n==================== {tag} ====================")
    for mname, a, b in [("E_A", yhA, yA), ("E_B", yhB, yB), ("F_A", yhA[:,192:], yA[:,192:]), ("F_B", yhB[:,192:], yB[:,192:])]:
        est, hiN, hi256, ps = grading_metric(a, b)
        print(f"  {mname}: est={est:.5f} | {len(yA)}-seq 95%hi={hiN:.5f} | proj 256-seq 95%hi={hi256:.5f} | med={np.median(ps):.4f} p90={np.percentile(ps,90):.4f} max={ps.max():.4f}")
    if tag.startswith("HELD-OUT"):
        print("  Per-output RMS (all / Q4):")
        for k in range(4):
            print(f"    yA[{k}]: {np.sqrt(np.mean((yhA[:,:,k]-yA[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhA[:,192:,k]-yA[:,192:,k])**2)):.5f}) | "
                  f"yB[{k}]: {np.sqrt(np.mean((yhB[:,:,k]-yB[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhB[:,192:,k]-yB[:,192:,k])**2)):.5f})")
