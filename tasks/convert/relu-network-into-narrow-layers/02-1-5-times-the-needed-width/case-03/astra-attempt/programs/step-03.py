# WHY: Find exact proportional preactivation groups and certify interval bounds over the whole box.
import numpy as np
s = np.load('/work/source_arrays.npz')
def group_rows(M, b):
    H = np.column_stack((M, b))
    reps, rows = [], []
    for h in H:
        found = False
        for j, r in enumerate(reps):
            nz = np.flatnonzero(r)
            if len(nz):
                a = h[nz[0]] / r[nz[0]]
                if np.array_equal(h, a*r):
                    rows.append((j, a))
                    found = True
                    break
        if not found:
            rows.append((len(reps), 1.0))
            reps.append(h.copy())
    D = np.zeros((len(H), len(reps)))
    for i, (j, a) in enumerate(rows):
        D[i,j] = a
    R = np.array(reps)
    assert np.array_equal(D @ R, H)
    return R[:,:-1], R[:,-1], D

def affine_bounds(M, b, lo, hi):
    pos, neg = np.maximum(M,0), np.minimum(M,0)
    return pos@lo + neg@hi + b, pos@hi + neg@lo + b

out = {}
lo, hi = s['box_lo'], s['box_hi']
for k in (1,2,3):
    M,b = s[f'src_W{k}'],s[f'src_b{k}']
    R,d,D = group_rows(M,b)
    pl,pu = affine_bounds(R,d,lo,hi)
    zl,zu = affine_bounds(M,b,lo,hi)
    print(f"Layer {k}: {len(R)} distinct affine rows")
    print("D:\n", D)
    print("Representative lower bounds:", pl)
    print("Representative upper bounds:", pu)
    out.update({f'R{k}':R, f'd{k}':d, f'D{k}':D,
                f'pl{k}':pl, f'pu{k}':pu,
                f'zl{k}':zl, f'zu{k}':zu})
    lo,hi = np.maximum(zl,0),np.maximum(zu,0)
np.savez('/work/algebra.npz', **out)
