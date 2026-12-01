# WHY: Compare symbolic affine expressions derived from weights, not network behavior.
import numpy as np
from scipy.spatial.distance import cdist

S = np.load("/work/symbolic.npz")
C = np.load("/work/certificate.npz")
reps = S["reps2"]
ga = sorted(set(C["A_group"][1,C["A_kind"][1]==2].astype(int)))
gb = sorted(set(C["B_group"][1,C["B_kind"][1]==2].astype(int)))
common = set(ga)&set(gb)
aa = [k for k in ga if k not in common]
bb = [k for k in gb if k not in common]
R = reps[:, :529]
norm = np.linalg.norm(R,axis=1)
Rn = R/norm[:,None]
dist = cdist(Rn[aa],Rn[bb])
pairs = [(a, bb[j], dist[i,j]) for i,a in enumerate(aa)
         for j in [np.argmin(dist[i])]]
print("Nearest normalized distance quantiles:",
      np.quantile([p[2] for p in pairs],[0,.1,.5,.9,1]))
print("Distinct B partners",len(set(b for a,b,d in pairs)))
deltas = []
for a,b,d in pairs:
    pivot = np.argmax(np.abs(R[a]))
    ratio = R[a,pivot]/R[b,pivot] if R[b,pivot] != 0 else np.nan
    delta = R[a]-ratio*R[b]
    deltas.append(delta)
    if len(deltas)<=12:
        nz = np.flatnonzero(delta)
        print("Pair",a,b,"distance",d,"ratio",ratio,
              "differing coefficients",len(nz),
              "entries",[(int(j),float(delta[j])) for j in nz[:25]])
D = np.array(deltas)
print("Difference-matrix singular values",np.linalg.svd(D,compute_uv=False)[:25])
print("Layer-2 expression coefficient ranges",
      [(n,float(np.max(np.abs(S[n+"_E2"])))) for n in ("A","B")])
print("Shared first-layer groups",len(S["reps1"]))
np.savez("/work/l2_alignment.npz",pairs=np.array(pairs),deltas=D)
