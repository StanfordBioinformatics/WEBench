# WHY: Test robustness of class-alignment signs using only supplied output weights.
import numpy as np
F=np.asarray(W["fc2_w"]); C=F-F.mean(axis=0)
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    vectors=[("target",D[c])]
    for r in changed:
        if r!=c:
            vectors += [(f"competitor{r}",D[r]),("target-minus-competitor",D[c]-D[r])]
    print("\nEDIT",j,"target",c)
    for name,d in vectors:
        print(name)
        for threshold in [0,.04,.06,.08,.10,.12]:
            m=F[c]>threshold
            print("F>",threshold,"n",m.sum(),"sum",round(d[m].sum(),5),
                  "positive",int((d[m]>0).sum()),"negative",int((d[m]<0).sum()),
                  "dot",round(d[m]@F[c,m],5))
        print("positive-head powers",
              [round(d@np.maximum(C[c],0)**p,7) for p in [1,2,3,4]])
    inds=np.argsort(F[c])[::-1][:18]
    print("top target-weight coords: index, weight, target delta, other delta")
    print([(int(i),round(F[c,i],4),round(D[c,i],5),
            round(sum(D[r,i] for r in changed if r!=c),5)) for i in inds])
    if len(changed)==2:
        s=D[changed].sum(axis=0)
        print("sum of changed rows: quantiles",np.quantile(abs(s),[0,.1,.25,.5,.75,.9,1]))
