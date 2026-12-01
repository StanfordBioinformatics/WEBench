# WHY: Summarize already returned EXECUTE logits and weight similarities.
# This performs no forward evaluation and fits no parameters or answer.
import numpy as np
def outputs(p):
    a=np.load(f"/work/pass_{p}.npz")
    printkeys=False
    for k in a.files:
        if "outputs" in k:
            return a[k].reshape(-1,8)
    raise ValueError(a.files)
L=np.concatenate([outputs(p) for p in range(5,13)])
conds=np.load("/work/portrait_design.npz")["conditions"]
pairs=[(0,5),(3,6),(1,2),(4,7)]
for i,cond in enumerate(conds):
    m=L[4*i:4*i+4].mean(0)
    spread=L[4*i:4*i+4].std(0)
    print(i,"/".join(cond),"mean logits",np.round(m,2),
          "contrasts",np.round([m[a]-m[b] for a,b in pairs],2))
H=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
H-=H.mean(0)
print("\nWithin-quad head difference norms")
for quad in ([0,3,5,6],[1,2,4,7]):
    for a in quad:
        for b in quad:
            if a<b: print(a,b,round(float(np.linalg.norm(H[a]-H[b])),4))
