# WHY: Apply the exact symbolic identity relu(z)-relu(-z)=z to affine expressions, without evaluating inputs.
import numpy as np,pickle,collections,math
with open("/work/symbolic.pkl","rb") as f:S=pickle.load(f)
r=S["residual"].copy()
for l in [2,1,0]:
    info=S["info"][l]; defs=info["defs"]; start=info["start"]
    lookup={tuple(e):k for k,e in enumerate(defs)}
    pairs=[]
    used=set()
    for k,e in enumerate(defs):
        if k in used:continue
        other=lookup.get(tuple(-v for v in e))
        if other is not None and other!=k:
            pairs.append((k,other)); used.update([k,other])
    print("L",l+1,"opposite pairs",len(pairs))
    canceled=0
    for k,j in pairs:
        ck,cj=int(r[start+k]),int(r[start+j])
        if ck and cj and ck==-cj:
            for v,a in enumerate(defs[k]):r[v]+=ck*a
            r[start+k]=0;r[start+j]=0;canceled+=1
    print(" canceled in residual",canceled,"remaining layer coeffs",sum(v!=0 for v in r[start:start+len(defs)]))
nz=[(j,int(v),float(v/2**S["yshift"])) for j,v in enumerate(r) if v]
print("Reduced residual nnz",len(nz))
print("First reduced coefficients",nz[:25])
for l,info in enumerate(S["info"],1):
    start=info["start"]
    vals=[abs(int(v)) for v in r[start:start+len(info["defs"])] if v]
    print("Layer",l,"coefficient magnitudes integer",collections.Counter(vals).most_common(10))
S["reduced_residual"]=r
with open("/work/symbolic_reduced.pkl","wb") as f:pickle.dump(S,f)
