# WHY: Inspect the given head weights (fc1, fc2, biases, mislabel matrix) - basic statistics, row norms, Gram matrix of fc2 rows - to see what signature the faulty fine-tune left. Weights-only analysis.
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
try:
    Wd = W
except NameError:
    import glob, os
    print("W not defined; files:", glob.glob('/work/*'), glob.glob('*'))
    raise
print(type(Wd))
keys = list(Wd.keys()) if hasattr(Wd, 'keys') else dir(Wd)
print(keys)
for k in keys:
    a = np.asarray(Wd[k])
    print(k, a.shape, a.dtype, 'mean %.4f std %.4f min %.4f max %.4f' % (a.mean(), a.std(), a.min(), a.max()))
F = np.asarray(Wd['fc1_w']); b1 = np.asarray(Wd['fc1_b']); G = np.asarray(Wd['fc2_w']); b2 = np.asarray(Wd['fc2_b']); M = np.asarray(Wd['mislabel_matrix'])
print('mislabel matrix:\n', M.astype(int))
print('b2:', b2)
print('fc2 row means:', G.mean(1))
print('fc2 row stds :', G.std(1))
print('fc2 row norms:', np.linalg.norm(G, axis=1))
print('fc2 row frac positive:', (G > 0).mean(1))
K = G @ G.T
print('Gram K = G G^T:\n', K)
d = np.sqrt(np.diag(K))
print('cosine matrix:\n', K / np.outer(d, d))
print('b1 stats: mean %.4f std %.4f min %.4f max %.4f' % (b1.mean(), b1.std(), b1.min(), b1.max()))
print('fc1 row norms (first 20):', np.linalg.norm(F, axis=1)[:20])
s = np.linalg.svd(F, compute_uv=False)
print('fc1 singular values (top 20):', s[:20])
print('fc1 singular values (bottom 5):', s[-5:])
np.savez('/work/head.npz', F=F, b1=b1, G=G, b2=b2, M=M)
