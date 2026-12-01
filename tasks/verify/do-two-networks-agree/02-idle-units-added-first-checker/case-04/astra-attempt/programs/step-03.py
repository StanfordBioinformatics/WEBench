# WHY: Compare symbolic pre-activation coefficients, not activations or outputs at any input.
import numpy as np
from scipy.spatial.distance import cdist
w = dict(np.load("/work/weights.npz"))
s = dict(np.load("/work/algebra.npz"))
c = dict(np.load("/work/certificate.npz"))
for l in (1,2,3):
    ka=c["a_kind"][l-1]; kb=c["b_kind"][l-1]
    ga=c["a_group"][l-1].astype(int); gb=c["b_group"][l-1].astype(int)
    a_groups=sorted(set(ga[ka==2])); b_groups=sorted(set(gb[kb==2]))
    print("\nlayer",l,"A/B/shared",len(a_groups),len(b_groups),len(set(a_groups)&set(b_groups)))
    R=s[f"reps{l}"]
    if l==2:
        ua=[g for g in b_groups if g not in a_groups]
        counts={}
        for g in ua[:15]:
            r=R[g]
            # Euclidean closest positive proportional row.
            Ar=R[a_groups]
            scales=(Ar@r)/(Ar*Ar).sum(axis=1)
            errors=np.linalg.norm(Ar*scales[:,None]-r,axis=1)
            j=int(np.argmin(errors)); ag=a_groups[j]
            d=r-Ar[j]*scales[j]
            ids=np.flatnonzero(np.abs(d)>1e-10)
            print("B group",g, "unit",np.flatnonzero((gb==g)&(kb==2)).tolist(),
                  "closest A",ag,"scale",scales[j],"error",errors[j],
                  "diff terms",[(int(k),round(float(d[k]),7)) for k in ids[:12]],"total",len(ids))
        # Pairing with unit scale avoids spreading a small perturbation across all terms.
        for g in ua[:10]:
            ds=np.max(np.abs(R[a_groups]-R[g]),axis=1)
            ag=a_groups[int(np.argmin(ds))]
            d=R[g]-R[ag]
            ids=np.flatnonzero(d)
            print("direct",g,ag,"max",ds.min(),"terms",[(int(k),float(d[k])) for k in ids[:20]],"n",len(ids))
for n in ("A","B"):
    print("\n",n,"layer1 stable units:")
    for i in np.flatnonzero(c[n.lower()+"_kind"][0]!=2):
        print(int(i),int(c[n.lower()+"_kind"][0,i]),"bias",float(w[n+"_b1"][i]),
              "lo/hi",float(s[n+"_lo1"][i]),float(s[n+"_hi1"][i]))
