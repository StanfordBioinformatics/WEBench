# WHY: Weight-only inspection of the head (row/column statistics, biases, singular values) to look for the signature of the faulty fine-tune (e.g. uniform shifts of the rows of the vanished/target classes). No network is run.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
try:
    W
except NameError:
    import glob, os
    print("W not defined; files:", glob.glob('/work/*'), glob.glob('./*'))
    raise
print({k: v.shape for k, v in W.items()})
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
M = W['mislabel_matrix']
print("mislabel matrix:\n", M.astype(int))
names = ["Abyss","AmBulldog","PitBull","Basset","Beagle","Bengal","Boxer","EgMau","EngSetter","GSP","MaineCoon","Staffy"]
print("fc2_b:", fc2_b)
print("fc2_w row stats: idx name mean std min max norm")
for j in range(12):
    r = fc2_w[j]
    print(j, names[j], "%.4f %.4f %.4f %.4f %.4f" % (r.mean(), r.std(), r.min(), r.max(), np.linalg.norm(r)), " frac neg: %.3f" % (r < 0).mean())
print("fc2_w overall mean/std:", fc2_w.mean(), fc2_w.std())
print("fc1_w overall mean/std/min/max:", fc1_w.mean(), fc1_w.std(), fc1_w.min(), fc1_w.max())
print("fc1_b mean/std/min/max:", fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max())
print("fc1_w row-mean stats: mean %.4f std %.4f min %.4f max %.4f" % (fc1_w.mean(1).mean(), fc1_w.mean(1).std(), fc1_w.mean(1).min(), fc1_w.mean(1).max()))
print("fc1_w col-mean stats: mean %.4f std %.4f min %.4f max %.4f" % (fc1_w.mean(0).mean(), fc1_w.mean(0).std(), fc1_w.mean(0).min(), fc1_w.mean(0).max()))
s1 = np.linalg.svd(fc1_w, compute_uv=False)
print("fc1_w singular values (top 20):", s1[:20])
print("fc1_w singular values (bottom 5):", s1[-5:])
s2 = np.linalg.svd(fc2_w, compute_uv=False)
print("fc2_w singular values:", s2)
print("fc2_w row correlation matrix:")
print(np.corrcoef(fc2_w))
print("fc2_w gram (row inner products):")
print(fc2_w @ fc2_w.T)
print("attn_q stats:", W['attn_q'].mean(), W['attn_q'].std(), W['attn_q'].min(), W['attn_q'].max())
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','conv1_b','conv2_b','conv3_b','conv4_b','conv5_b','conv6_b']:
    print(k, "mean %.4f std %.4f min %.4f max %.4f" % (W[k].mean(), W[k].std(), W[k].min(), W[k].max()))
