# WHY: Compare symbolic pre-activation coefficients to diagnose why the candidate certificate does not yet close.
import numpy as np
s=np.load("/work/algebra_state.npz")
c=np.load("/work/certificate_work.npz")
for l in [1,2,3]:
    aa=s[f"A_pre{l}"]
    bb=s[f"B_pre{l}"]
    ia=np.where(c["A_kind"][l-1]==2)[0]
    ib=np.where(c["B_kind"][l-1]==2)[0]
    a=aa[ia]/np.max(np.abs(aa[ia]),axis=1,keepdims=True)
    b=bb[ib]/np.max(np.abs(bb[ib]),axis=1,keepdims=True)
    d=np.max(np.abs(a[:,None,:]-b[None,:,:]),axis=2)
    best=np.argmin(d,axis=1)
    mins=d[np.arange(len(a)),best]
    print("Layer",l,"nearest max-error quantiles",np.quantile(mins,[0,.25,.5,.75,1]),
          "exact matches",np.sum(mins==0))
    if l==2:
        bad=np.where(mins>0)[0]
        for q in bad[:12]:
            i,j=ia[q],ib[best[q]]
            ratio=aa[i,np.argmax(np.abs(bb[j]))]/bb[j,np.argmax(np.abs(bb[j]))]
            delta=aa[i]-ratio*bb[j]
            nz=np.flatnonzero(delta)
            print("A",i,"B",j,"ratio",ratio,"error",mins[q],"nonzeros",len(nz),
                  "delta",[(int(k),float(delta[k])) for k in nz[:35]])
        # Also check exact proportional matching without byte-string keys.
        print("Different groups despite exact proportionality:",
              [(int(ia[q]),int(ib[best[q]])) for q in np.where(mins==0)[0]
               if c["A_group"][l-1,ia[q]] != c["B_group"][l-1,ib[best[q]]]][:20])
