# WHY: Rewrite negative multiples of ReLU(affine(x)) as absolute-value penalties,
# using relu(z)=(z+abs(z))/2. This is a symbolic weight transformation.
import numpy as np, pickle
with open("/work/algebra.pkl","rb") as f: S=pickle.load(f)
ids=sorted(S["needed"])
affine={j:S["atoms"][j-13]["expr"][:13].copy()
        for j in ids if not np.any(S["atoms"][j-13]["expr"][13:])}
forms={}
for j in ids:
    if j in affine: continue
    p=S["atoms"][j-13]["expr"]
    residual=p[:13].copy()
    ab={}; parents={}
    for t in np.flatnonzero(p[13:])+13:
        t=int(t)
        if t in affine:
            residual += (p[t]/2)*affine[t]
            ab[t]=float(p[t]/2)
        else:
            parents[t]=float(p[t])
    forms[j]=dict(residual=residual,absolute=ab,parents=parents)
    print("atom",j,"residual",residual,"abs coefficients",ab,"parent coefficients",parents)
with open("/work/abs_forms.pkl","wb") as f:
    pickle.dump(dict(affine=affine,forms=forms),f)
