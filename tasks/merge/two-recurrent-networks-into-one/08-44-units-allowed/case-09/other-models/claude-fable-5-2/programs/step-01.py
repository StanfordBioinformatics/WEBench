# WHY: inspect the source weights for structure (dead/duplicate units, norms, ranks) to choose a merge design
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
try:
    keys = list(W.keys())
except Exception as e:
    print("W access error", e); keys = []
for k in keys:
    print(k, W[k].shape, W[k].dtype, float(np.abs(W[k]).max()))
H = 64
for p in 'AB':
    Wih = W[p+'_W_ih']; Whh = W[p+'_W_hh']; bih = W[p+'_b_ih']; bhh = W[p+'_b_hh']; V = W[p+'_V']; c = W[p+'_c']
    print('=====', p)
    for g, name in enumerate('rzn'):
        sl = slice(g*H, (g+1)*H)
        print(name, 'Wih row norms', np.linalg.norm(Wih[sl], axis=1))
        print(name, 'Whh row norms', np.linalg.norm(Whh[sl], axis=1))
        print(name, 'Whh col norms', np.linalg.norm(Whh[sl], axis=0))
        print(name, 'b_ih', bih[sl])
        print(name, 'b_hh', bhh[sl])
        print(name, 'svd Whh', np.linalg.svd(Whh[sl], compute_uv=False))
        print(name, 'svd Wih', np.linalg.svd(Wih[sl], compute_uv=False))
    print('V col norms', np.linalg.norm(V, axis=0))
    print('svd V', np.linalg.svd(V, compute_uv=False))
    print('c', c)
    print('svd full Whh', np.linalg.svd(Whh, compute_uv=False))
    print('exact zeros frac Whh', np.mean(Whh == 0), 'Wih', np.mean(Wih == 0), 'V', np.mean(V == 0))
