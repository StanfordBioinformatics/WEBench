# WHY: Compare Pass 1 (cand_v1) and Pass 2 (cand_v2a, cand_v2b, cand_v2c) outputs against source A and B on all four grading metrics.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
yA = p1['A__outputs']
yB = p1['B__outputs']

def eval_one(name, yc):
    print(f"\n=== {name} ===")
    for src_nm, yt, sl_y in [('A', yA, slice(0, 4)), ('B', yB, slice(4, 8))]:
        yh = yc[:, :, sl_y]
        parts = []
        for tag, sl_t in [('ALL', slice(None)), ('Q4 ', slice(192, None))]:
            y_t = yt[:, sl_t, :]
            y_h = yh[:, sl_t, :]
            ybar = y_t.mean(axis=(0, 1), keepdims=True)
            num_i = np.sum((y_h - y_t)**2, axis=(1, 2))
            den_i = np.sum((y_t - ybar)**2, axis=(1, 2))
            r_hat = np.sum(num_i) / np.sum(den_i)
            n = len(num_i)
            diff = (num_i - r_hat * den_i) / den_i.mean()
            var_r = np.var(diff, ddof=1) / n
            r_hi = r_hat + 1.96 * np.sqrt(var_r)
            parts.append(f"{tag}: E={np.sqrt(r_hat):.5f} (CI95_hi={np.sqrt(r_hi):.5f}, max_seq={np.max(np.sqrt(num_i/den_i)):.5f})")
        print(f"  {src_nm}: " + "  |  ".join(parts))

eval_one('cand_v1  (W_bal, L-BFGS-B)', p1['cand_v1__outputs'])
eval_one('cand_v2a (Casc-Opt + K_casc)', p2['cand_v2a__outputs'])
eval_one('cand_v2b (Casc-Opt + K_unfilt)', p2['cand_v2b__outputs'])
eval_one('cand_v2c (Casc-Opt + Cr_leaky)', p2['cand_v2c__outputs'])
