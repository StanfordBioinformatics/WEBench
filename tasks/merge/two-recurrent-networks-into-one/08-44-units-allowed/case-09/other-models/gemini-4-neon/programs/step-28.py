# WHY: Compare cand_v3b and cand_v3c across 24 fresh iid sequences (Passes 4-9), 29 combined iid sequences (Passes 1/3 + 4-9), and 4 stress sequences (Pass 10) using the exact grading formulas and delta-method 95% confidence intervals.
import numpy as np

def load_batches(pass_ids):
    yA_list, yB_list, v3b_list, v3c_list = [], [], [], []
    for pid in pass_ids:
        d = np.load(f'/work/pass_{pid}.npz')
        yA_list.append(d['A__outputs'])
        yB_list.append(d['B__outputs'])
        v3b_list.append(d['cand_v3b__outputs'])
        v3c_list.append(d['cand_v3c__outputs'])
    return (np.concatenate(yA_list, axis=0),
            np.concatenate(yB_list, axis=0),
            np.concatenate(v3b_list, axis=0),
            np.concatenate(v3c_list, axis=0))

def eval_set(title, yA, yB, yc_dict):
    print(f"\n================ {title} (N={len(yA)} sequences) ================")
    for cname, yc in yc_dict.items():
        print(f"  Candidate: {cname}")
        assert np.all(np.isfinite(yc)), f"Non-finite output in {cname}!"
        for src_nm, yt, sl_y in [('A', yA, slice(0, 4)), ('B', yB, slice(4, 8))]:
            yh = yc[:, :, sl_y]
            for tag, sl_t in [('E (1..256)  ', slice(None)), ('F (193..256)', slice(192, None))]:
                y_t = yt[:, sl_t, :]
                y_h = yh[:, sl_t, :]
                ybar = y_t.mean(axis=(0, 1), keepdims=True)
                num_i = np.sum((y_h - y_t)**2, axis=(1, 2))
                den_i = np.sum((y_t - ybar)**2, axis=(1, 2))
                r_hat = np.sum(num_i) / np.sum(den_i)
                n = len(num_i)
                # Delta method for ratio R = sum(num_i) / sum(den_i) = mean(num_i) / mean(den_i)
                # Var(R_hat) = (1 / (n * mean(den)^2)) * (s_num^2 - 2 R s_nd + R^2 s_den^2)
                #            = Var(num_i - R_hat * den_i, ddof=1) / (n * mean(den)^2)
                diff = (num_i - r_hat * den_i) / den_i.mean()
                se_r = np.sqrt(np.var(diff, ddof=1) / n)
                # Check both z=1.96 (normal) and t_{n-1, 0.975}
                from scipy import stats
                t_crit = stats.t.ppf(0.975, df=n-1)
                r_hi_z = r_hat + 1.96 * se_r
                r_hi_t = r_hat + t_crit * se_r
                seq_e = np.sqrt(num_i / den_i)
                print(f"    {src_nm} {tag}: est={np.sqrt(r_hat):.5f} | CI95_hi(z)={np.sqrt(r_hi_z):.5f}, CI95_hi(t)={np.sqrt(r_hi_t):.5f} | "
                      f"p50={np.median(seq_e):.5f}, p90={np.percentile(seq_e,90):.5f}, max={seq_e.max():.5f}")

# 1. 24 fresh iid sequences (Passes 4..9)
yA24, yB24, v3b24, v3c24 = load_batches([4, 5, 6, 7, 8, 9])
eval_set("24 Fresh IID Validation Sequences (Passes 4-9)", yA24, yB24, {'cand_v3b (W_eq)': v3b24, 'cand_v3c (W_mild)': v3c24})

# 2. Combined 29 iid sequences (Passes 1/3 + 4..9)
p1 = np.load('/work/pass_1.npz')
p3 = np.load('/work/pass_3.npz')
yA29 = np.concatenate([p1['A__outputs'], yA24], axis=0)
yB29 = np.concatenate([p1['B__outputs'], yB24], axis=0)
v3b29 = np.concatenate([p3['cand_v3b__outputs'], v3b24], axis=0)
v3c29 = np.concatenate([p3['cand_v3c__outputs'], v3c24], axis=0)
eval_set("29 Combined IID Sequences (Passes 1/3 + 4-9)", yA29, yB29, {'cand_v3b (W_eq)': v3b29, 'cand_v3c (W_mild)': v3c29})

# 3. Stress sequences (Pass 10)
p10 = np.load('/work/pass_10.npz')
yAs, yBs = p10['A__outputs'], p10['B__outputs']
print("\n================ 4 Extreme Stress Sequences (Pass 10) ================")
for cname, yc in [('cand_v3b (W_eq)', p10['cand_v3b__outputs']), ('cand_v3c (W_mild)', p10['cand_v3c__outputs'])]:
    print(f"  Candidate: {cname} (finite={np.all(np.isfinite(yc))}, maxabs={np.max(np.abs(yc)):.4f})")
    for i in range(4):
        eA = np.linalg.norm(yc[i, :, 0:4] - yAs[i]) / np.linalg.norm(yAs[i] - yAs[i].mean(axis=0))
        eB = np.linalg.norm(yc[i, :, 4:8] - yBs[i]) / np.linalg.norm(yBs[i] - yBs[i].mean(axis=0))
        fA = np.linalg.norm(yc[i, 192:, 0:4] - yAs[i, 192:]) / max(1e-8, np.linalg.norm(yAs[i, 192:] - yAs[i, 192:].mean(axis=0)))
        fB = np.linalg.norm(yc[i, 192:, 4:8] - yBs[i, 192:]) / max(1e-8, np.linalg.norm(yBs[i, 192:] - yBs[i, 192:].mean(axis=0)))
        print(f"    Stress seq {i}: E_A={eA:.5f}, F_A={fA:.5f} | E_B={eB:.5f}, F_B={fB:.5f}")
