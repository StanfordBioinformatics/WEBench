# WHY: Locate possible suppressed channel/unit subsets using weight changes alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
data={}
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(dc,full_matrices=False)
    direction=v[0].copy()
    if direction.sum()<0: direction=-direction
    coeff=dc@direction
    f=W[p+"_fc1_w"]; df=f-W["base_fc1_w"]
    o=W[p+"_fc2_w"]; oc=o-o.mean(0)
    data[p]=dict(coeff=coeff,dc=np.linalg.norm(dc,axis=1),
                 csum=c.sum(1),df=np.linalg.norm(df,axis=1),
                 fsum=f.sum(1),out=np.linalg.norm(oc,axis=0))
    print(p,"conv6 projection sorted", np.sort(coeff))
    print(p,"fc1 delta row norms sorted", np.sort(data[p]["df"]))
    print(p,"conv6 projection threshold counts",[(t,int((coeff<t).sum())) for t in [-1.1,-.9,-.7,-.5,-.3,-.1]])
    print(p,"dominant direction similarity to all-ones", direction.sum()/np.sqrt(len(direction)))
print("index | A: conv6 coefficient, delta norm, row sum; fc1 delta norm, sum, output norm | B: same")
for i in range(128):
    fields=[]
    for p in ["A","B"]:
        d=data[p]
        fields.append(" ".join(f"{d[k][i]:7.3f}" for k in ["coeff","dc","csum","df","fsum","out"]))
    print(f"{i:3d} | "+" | ".join(fields))
np.savez("/work/weight_diagnostics.npz", **{p+"_"+k:v for p,d in data.items() for k,v in d.items()})
