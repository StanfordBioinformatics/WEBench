# WHY: Evaluate Pass 3 candidates (cand_v3a, cand_v3b, cand_v3c) vs cand_v1 against Pass 1's source A and B outputs.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p3 = np.load('/work/pass_3.npz')
yA = p1['A__outputs']
yB = p1['B__outputs']

def eval_one(name, yc):
    print(f"\n=== {name} ===")
    for src_nm, yt, sl_y in [('A', yA, slice(0, 4)), ('B', yB, slice(4, 8))]:
        yh = yc[:, :, sl_y]
        parts = []
        for tag, sl_t in [('ALL', slice(None)), ('Q4 ', slice(192, None))]:
            y_t = yt[:, sl_t, :]; y_h = yh[:, sl_t, :]
            ybar = y_t.mean(axis=(0, 1), keepdims=True)
            num_i = np.sum((y_h - y_t)**2, axis=(1, 2))
            den_i = np.sum((y_t - ybar)**2, axis=(1, 2))
            r_hat = np.sum(num_i) / np.sum(den_i)
            diff = (num_i - r_hat * den_i) / den_i.mean()
            var_r = np.var(diff, ddof=1) / len(num_i)
            r_hi = r_hat + 1.96 * np.sqrt(var_r)
            parts.append(f"{tag}: E={np.sqrt(r_hat):.5f} (CI95_hi={np.sqrt(r_hi):.5f}, max_seq={np.max(np.sqrt(num_i/den_i)):.5f})")
        print(f"  {src_nm}: " + "  |  ".join(parts))

eval_one('cand_v1  (W_bal, 800 L-BFGS)',  p1['cand_v1__outputs'])
eval_one('cand_v3a (W_bal, polished)',    p3['cand_v3a__outputs'])
eval_one('cand_v3b (W_eq,  polished)',    p3['cand_v3b__outputs'])
eval_one('cand_v3c (W_mild, polished)',   p3['cand_v3c__outputs'])
