# WHY: Recover integer affine rays and merge proportional hidden units using ReLU's positive homogeneity; no inputs or activations are computed.
import numpy as np
D = np.load("/work/source_weights.npz")
np.set_printoptions(precision=11, suppress=True, linewidth=180)
def primitive(v, bound):
    vmax = np.max(np.abs(v))
    for m in range(1, bound + 1):
        s = vmax/m
        z = np.rint(v/s)
        err = np.max(np.abs(v/s-z))
        if err < 1e-8:
            return z.astype(np.int64), s, err
    raise ValueError(("no integer ray", v))
R1 = np.column_stack([D["W1"], D["b1"]])
p1, s1 = [], []
for i, v in enumerate(R1):
    p,s,e = primitive(v, 7)
    p1.append(p); s1.append(s)
    print("layer1", i, "primitive", p, "scale", s, "residual", e)
p1, s1 = np.array(p1), np.array(s1)
U1 = []
g1 = []
for p in p1:
    matches = [i for i,u in enumerate(U1) if np.array_equal(p,u)]
    if matches: g1.append(matches[0])
    else: g1.append(len(U1)); U1.append(p)
U1 = np.array(U1); g1 = np.array(g1)
T1 = np.zeros((9,len(U1)))
T1[np.arange(9),g1] = s1
B2 = D["W2"] @ T1
R2 = np.column_stack([B2,D["b2"]])
print("Unique first affine rows:\n", U1)
print("First grouping:", g1)
print("Reduced second affine weights:\n", R2)
p2, s2 = [], []
for i, v in enumerate(R2):
    p,s,e = primitive(v, 200)
    p2.append(p); s2.append(s)
    print("layer2",i,"primitive",p,"scale",s,"residual",e)
p2, s2 = np.array(p2), np.array(s2)
np.savez("/work/reduction.npz", U1=U1, g1=g1, s1=s1, T1=T1, B2=B2, p2=p2, s2=s2)
