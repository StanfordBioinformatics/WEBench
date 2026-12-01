# WHY: inspect fc2 weights/biases and the pair structure (weights-only analysis) to choose a merge design
import numpy as np, os
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(type(W), list(W.keys()) if hasattr(W,'keys') else None)
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b']); red = np.array(W['redirect']).astype(int)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b'])
print('redirect:\n', red.T)
print('fc2_w shape', fc2_w.shape, 'fc2_b', fc2_b)
print('row norms', np.linalg.norm(fc2_w,axis=1))
print('col-sum abs max (zero-sum columns?)', np.abs(fc2_w.sum(0)).max(), 'mean abs col sum', np.abs(fc2_w.sum(0)).mean(), 'typical |w|', np.abs(fc2_w).mean())
print('bias sum', fc2_b.sum())
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
nrm = np.sqrt(np.diag(G))
C = G / np.outer(nrm, nrm)
print('centered row norms', nrm)
print('cosine (centered) between partners:')
for s,t in red:
    others = [c for c in range(20) if c not in (s,t)]
    print(f'  s={s:2d} t={t:2d} cos(s,t)={C[s,t]: .3f}  mean cos(s,other)={C[s,others].mean(): .3f} max cos(s,other)={C[s,others].max(): .3f} (argmax {others[int(np.argmax(C[s,others]))]})  mean cos(t,other)={C[t,others].mean(): .3f} max={C[t,others].max(): .3f} (argmax {others[int(np.argmax(C[t,others]))]})')
print('full cosine matrix (centered rows):')
print(C)
print('fc1_b stats: min %.3f max %.3f mean %.3f' % (fc1_b.min(), fc1_b.max(), fc1_b.mean()))
print('fc1_w row norms: min %.3f max %.3f mean %.3f' % (np.linalg.norm(fc1_w,axis=1).min(), np.linalg.norm(fc1_w,axis=1).max(), np.linalg.norm(fc1_w,axis=1).mean()))
print('fc2 col norms (per fc1 unit): ', np.sort(np.linalg.norm(fc2_w,axis=0)))
sv = np.linalg.svd(Wc, compute_uv=False)
print('singular values of centered fc2_w:', sv)
print('files in /work:', os.listdir('/work') if os.path.exists('/work') else None)
