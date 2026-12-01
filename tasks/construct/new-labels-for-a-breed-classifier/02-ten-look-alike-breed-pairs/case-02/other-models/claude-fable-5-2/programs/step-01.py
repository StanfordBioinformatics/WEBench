# WHY: inspect fc2 geometry (row norms, pair cosines, Gram structure, biases) to design the 20->10 merge from weights only; no network is run
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
print(type(W))
try:
    keys = list(W.keys())
except Exception as e:
    keys = list(W.files)
for k in keys:
    a = np.asarray(W[k]); print(k, a.shape, a.dtype, float(np.abs(a).max()))
fc2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
names = ['Abyssinian','Bengal','Birman','Bombay','Ragdoll','RussianBlue','AmBulldog','AmPitBull','Boxer','EngCocker','EngSetter','Havanese','Keeshond','Leonberger','MinPinscher','Newfoundland','Pug','Samoyed','StaffBull','Yorkshire']
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
norms = np.linalg.norm(fc2, axis=1)
print('row norms', norms)
print('biases', b2)
print('norm of sum of rows', np.linalg.norm(fc2.sum(0)), 'mean row norm', norms.mean(), 'sum of biases', b2.sum())
G = fc2 @ fc2.T
C = G / np.outer(norms, norms)
print('cosine matrix:')
print(C)
for c,(a,b) in enumerate(pairs):
    order = np.argsort(-C[a]); ra = list(order).index(b)   # rank of partner among a's neighbours (0 = self)
    order = np.argsort(-C[b]); rb = list(order).index(a)
    print(f'class {c}: {names[a]:12s} {names[b]:12s} cos={C[a,b]:+.3f} norms=({norms[a]:.2f},{norms[b]:.2f}) partner rank a->b {ra}, b->a {rb}  |sum|={np.linalg.norm(fc2[a]+fc2[b]):.2f} |diff|={np.linalg.norm(fc2[a]-fc2[b]):.2f} b=({b2[a]:+.3f},{b2[b]:+.3f})')
# centered Gram
Wc = fc2 - fc2.mean(0, keepdims=True)
Gc = Wc @ Wc.T
ev = np.linalg.eigvalsh(Gc)
print('eigs centered Gram', ev[::-1])
sv = np.linalg.svd(fc2, compute_uv=False)
print('singular values fc2', sv)
# fc1 summary
f1 = np.asarray(W['fc1_w'], dtype=np.float64); fb = np.asarray(W['fc1_b'], dtype=np.float64)
print('fc1_b min/mean/max', fb.min(), fb.mean(), fb.max())
print('fc1 row norms min/mean/max', np.linalg.norm(f1,axis=1).min(), np.linalg.norm(f1,axis=1).mean(), np.linalg.norm(f1,axis=1).max())
print('fc2 column norms (per fc1 unit) sorted', np.sort(np.linalg.norm(fc2,axis=0))[::-1][:20], '... min', np.linalg.norm(fc2,axis=0).min())
print('attn_q norm', np.linalg.norm(np.asarray(W['attn_q'])))
