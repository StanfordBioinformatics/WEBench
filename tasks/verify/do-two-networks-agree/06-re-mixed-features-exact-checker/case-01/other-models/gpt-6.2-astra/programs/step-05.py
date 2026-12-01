# WHY: Characterize sparse or gated forms in the unmatched layer-2 groups and their symbolic ranges over the box.
import numpy as np,pickle,collections
with open("/work/symbolic.pkl","rb") as f:E,U,delta,D,ans=pickle.load(f)
def gr(n,l):
    return set(ans[f"{n}_group"][l][ans[f"{n}_kind"][l]==2].astype(int))
a,b=gr("a",1),gr("b",1)
e2=np.array(E[1],int)
for label,sel in (("common",a&b),("A only",a-b),("B only",b-a)):
    print(label,"nnz",collections.Counter(np.count_nonzero(e2[k]) for k in sel))
    print("nnz of x",collections.Counter(np.count_nonzero(e2[k,1:17]) for k in sel))
    for k in sorted(sel)[:10]:
        r=e2[k]
        print("group",k,"affine",r[:17],"g1 coeffs (nonzeros)",[(i,t) for i,t in enumerate(r[17:].tolist()) if t][:25],"u",U[1][k])
