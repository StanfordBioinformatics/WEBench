# WHY: Algebraically simplify the weight-defined network using ReLU identities,
# retaining an equivalent symbolic DAG rather than evaluating any input.
import numpy as np

N = 12 + 6*64
# Every row is an affine expression: constant, then x, then symbolic ReLU atoms.
H = np.zeros((12, N+1))
H[:, 1:13] = np.eye(12)
atoms, origins, lookup = [], [], {}
for k in range(1, 7):
    P = W[f"W{k}"] @ H
    P[:, 0] += W[f"b{k}"]
    Hnext = np.zeros((64, N+1))
    made, linear, zero = 0, 0, 0
    for j, p in enumerate(P):
        # All atoms are nonnegative. These simple domain bounds certify some identities.
        lb = p[0] - np.abs(p[1:13]).sum()
        ub = p[0] + np.abs(p[1:13]).sum()
        if np.any(p[13:] < 0): lb = -np.inf
        if np.any(p[13:] > 0): ub = np.inf
        if lb >= 0:
            Hnext[j] = p
            linear += 1
            continue
        if ub <= 0:
            zero += 1
            continue
        nz = np.flatnonzero(p[1:])
        first = p[1+nz[0]] if len(nz) else p[0]
        scale = np.copysign(2.0**np.floor(np.log2(abs(first))), first)
        canon = p / scale
        canon[canon == 0] = 0.0
        key = canon.tobytes()
        if key not in lookup:
            idx = len(atoms)
            lookup[key] = idx
            atoms.append(canon.copy())
            origins.append((k,j))
            made += 1
        idx = lookup[key]
        Hnext[j, 13+idx] = abs(scale)
        if scale < 0:
            Hnext[j] -= abs(scale)*canon
    H = Hnext
    print("layer", k, "new atoms", made, "linear", linear, "zero", zero,
          "total atoms", len(atoms), "largest symbolic coefficient", np.max(np.abs(H)))
out = (W["W7"] @ H)[0]
out[0] += W["b7"][0]
A = np.array(atoms)
needed = set(np.flatnonzero(out[13:]))
for i in range(len(atoms)-1, -1, -1):
    if i in needed:
        needed.update(np.flatnonzero(A[i,13:]))
ids = np.array(sorted(needed), dtype=int)
cols = np.r_[np.arange(13), 13+ids]
Ar = A[ids][:,cols]
cr = out[cols]
org = np.array(origins)[ids]
np.savez("/work/reduced.npz", A=Ar, c=cr, origins=org, original_ids=ids)
print("Relevant atoms:", len(ids), "by original layer:", np.bincount(org[:,0], minlength=7))
print("Output constant:", cr[0], "linear x:", cr[1:13])
print("Output atom coefficients:", [(i, v) for i,v in enumerate(cr[13:]) if v])
for i, row in enumerate(Ar):
    print("atom", i, "origin", tuple(org[i]), "constant", row[0],
          "x", row[1:13].tolist(),
          "parents", [(int(j),float(row[13+j])) for j in np.flatnonzero(row[13:])])
