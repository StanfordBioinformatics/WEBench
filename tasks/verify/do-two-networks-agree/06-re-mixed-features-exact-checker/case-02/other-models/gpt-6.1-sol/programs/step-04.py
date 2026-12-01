# WHY: Compare exact affine expressions and weight-derived subspaces to diagnose
# the failed certificate; no pointwise network evaluation is performed.
import sys, pickle, numpy as np
sys.path.insert(0,"/work")
from certify import bound
S=pickle.load(open("/work/state.pkl","rb"))
for l,L in enumerate(S["layers"],1):
    print("\nLayer",l, "variable count",L["nold"])
    for n in "AB":
        arr=np.array(L["bounds"][n],dtype=float)/L["d"]
        amb=S["kinds"][n][l-1]==2
        print(n,"ambiguous bound ranges:",arr[amb].min(axis=0),arr[amb].max(axis=0))
    if l==1:
        print("First-layer groups by coefficient support:",
              np.unique([sum(v!=0 for v in e[:-1]) for e in L["definitions"]],return_counts=True))
        print("First-layer group examples:",L["definitions"][:8])
    else:
        ga=sorted(set(S["groups"]["A"][l-1,S["kinds"]["A"][l-1]==2].astype(int)))
        gb=sorted(set(S["groups"]["B"][l-1,S["kinds"]["B"][l-1]==2].astype(int)))
        ea=np.array([L["definitions"][k] for k in ga],dtype=float)
        eb=np.array([L["definitions"][k] for k in gb],dtype=float)
        # Ignore bias for alignment, retain it in reported residuals.
        an=ea/np.linalg.norm(ea[:,:-1],axis=1)[:,None]
        bn=eb/np.linalg.norm(eb[:,:-1],axis=1)[:,None]
        dist=np.linalg.norm(an[:,None,:]-bn[None,:,:],axis=2)
        best=dist.argmin(axis=1)
        print("Nearest expression distances:",np.quantile(dist.min(axis=1),[0,.25,.5,.75,1]))
        pairs=[(ga[j],gb[k],dist[j,k]) for j,k in enumerate(best) if ga[j]!=gb[k]]
        print("Unmatched nearest pairs first 12:",pairs[:12])
        residuals=[]
        for ka,kb,dst in pairs:
            a=np.array(L["definitions"][ka],dtype=object)
            b=np.array(L["definitions"][kb],dtype=object)
            # Infer the predominant exact proportionality ratio from coefficient ratios.
            from fractions import Fraction
            from collections import Counter
            ratios=Counter(Fraction(int(av),int(bv)) for av,bv in zip(a,b) if av and bv)
            r,c=ratios.most_common(1)[0]
            diff=a*r.denominator-b*r.numerator
            residuals.append([int(v) for v in diff])
            if len(residuals)<=5:
                print("pair",ka,kb,"ratio",str(r),"matching ratios",c,
                      "residual",[(i,int(v)) for i,v in enumerate(diff) if v][:45])
        if residuals:
            rr=np.array(residuals,dtype=float)
            print("Residual nonzero columns:",np.flatnonzero(np.any(rr!=0,axis=0)).tolist())
            print("Residual singular values:",np.linalg.svd(rr,compute_uv=False)[:12])
