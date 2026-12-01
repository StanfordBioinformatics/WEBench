# WHY: Compute exact grading metrics and delta-method 95% upper bounds for /work/answer.npz on Pass 11 (5 unseen sequences) and pooled across all 34 independent iid sequences (Passes 1/3, 4-9, 11).
import numpy as np
from scipy import stats

p11 = np.load('/work/pass_11.npz')
yA11, yB11, ans11 = p11['A__outputs'], p11['B__outputs'], p11['answer__outputs']

# Also pool all 34 iid sequences evaluated on cand_v3c / answer.npz (identical files)
p1 = np.load('/work/pass_1.npz')
p3 = np.load('/work/pass_3.npz')
yA_list = [p1['A__outputs']]
yB_list = [p1['B__outputs']]
yc_list = [p3['cand_v3c__outputs']]
for pid in range(4, 10):
    d = np.load(f'/work/pass_{pid}.npz')
    yA_list.append(d['A__outputs'])
    yB_list.append(d['B__outputs'])
    yc_list.append(d['cand_v3c__outputs'])
yA_list.append(yA11); yB_list.append(yB11); yc_list.append(ans11)

yA34 = np.concatenate(yA_list, axis=0)
yB34 = np.concatenate(yB_list, axis=0)
yc34 = np.concatenate(yc_list, axis=0)

def summarize(title, yA, yB, yc):
    print(f"\n=== {title} (N={len(yA)}) ===")
    assert np.all(np.isfinite(yc))
    for nm, yt, sl_y in [('A', yA, slice(0, 4)), ('B', yB, slice(4, 8))]:
        yh = yc[:, :, sl_y]
        for tag, sl_t in [('E (1..256)  ', slice(None)), ('F (193..256)', slice(192, None))]:
            y_t = yt[:, sl_t, :]; y_h = yh[:, sl_t, :]
            ybar = y_t.mean(axis=(0, 1), keepdims=True)
            num_i = np.sum((y_h - y_t)**2, axis=(1, 2))
            den_i = np.sum((y_t - ybar)**2, axis=(1, 2))
            r_hat = np.sum(num_i) / np.sum(den_i)
            n = len(num_i)
            diff = (num_i - r_hat * den_i) / den_i.mean()
            se_r = np.sqrt(np.var(diff, ddof=1) / n)
            r_hi_z = r_hat + 1.96 * se_r
            r_hi_t = r_hat + stats.t.ppf(0.975, df=n-1) * se_r
            seq_e = np.sqrt(num_i / den_i)
            print(f"  {nm} {tag}: est={np.sqrt(r_hat):.5f} | CI95_hi(z)={np.sqrt(r_hi_z):.5f}, CI95_hi(t)={np.sqrt(r_hi_t):.5f} | max_seq={seq_e.max():.5f}")

summarize("Pass 11 Final Check (/work/answer.npz)", yA11, yB11, ans11)
summarize("Pooled 34 IID Sequences (/work/answer.npz == cand_v3c)", yA34, yB34, yc34)
