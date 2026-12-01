# WHY: Determine whether factor rounding, common-row offsets, or affine scaling explain the reference's numerical precision.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R2=r["R2"]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for j in [1,2,3,4,7,9]:
    for k in [1,2]:
        U=W[f"cand{j}_U{k}"]; V=W[f"cand{j}_V{k}"]
        nz=np.linalg.norm(V,axis=0)>1e-10
        print(j,k,"U exactly float32 fraction",np.mean(U==U.astype(np.float32).astype(float)),
              "V exactly float32 fraction",np.mean(V==V.astype(np.float32).astype(float)),
              "V orthogonality error",np.linalg.norm(V[:,nz].T@V[:,nz]-np.eye(sum(nz))))
T=R2-B
ranked=[]
for strength in np.arange(.05,3.001,.005):
    C=B+T/strength
    e=np.abs(C-C.astype(np.float32).astype(float))
    spacing=np.abs(np.spacing(C.astype(np.float32)).astype(float))
    ranked.append((np.mean(e/spacing),float(strength),float(np.mean(e<1e-12))))
print("Best scalar-grid float32 consistency",sorted(ranked)[:15])
for name,C in [("source",B),("reference",R2)]:
    E=C[1:]-C[0]
    for bits in [27,28,29,30,31,32,33,34]:
        raw=np.ldexp(C,bits); diff=np.ldexp(E,bits)
        print(name,bits,"raw lattice fraction",np.mean(np.abs(raw-np.round(raw))<1e-4),
              "row-difference lattice fraction",np.mean(np.abs(diff-np.round(diff))<1e-4))
