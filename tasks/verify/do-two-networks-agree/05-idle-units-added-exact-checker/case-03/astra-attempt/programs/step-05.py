# WHY: Find exact symbolic residuals between nearly aligned weight expressions.
# Similarities here are between coefficients, never sampled activations.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.spatial.distance import cdist
R=pickle.load(open("/work/symbolic.pkl","rb"))
h=R["history"][1]
Z={n:np.asarray(h["Z"][n],dtype=float) for n in "AB"}
ZA=Z["A"]/np.linalg.norm(Z["A"],axis=1,keepdims=True)
ZB=Z["B"]/np.linalg.norm(Z["B"],axis=1,keepdims=True)
dist=cdist(ZA,ZB)
nearest=dist.argmin(axis=1)
print("nearest residual norms quantiles:",np.quantile(dist.min(axis=1),[0,.25,.5,.6,.75,.9,.95,1]))
patterns=collections.Counter()
records=[]
for i,j in enumerate(nearest):
    if h["unitdata"]["A"][i][0]!=2: continue
    a,b=h["Z"]["A"][i],h["Z"]["B"][j]
    k=int(np.argmax(np.abs(Z["A"][i])))
    if not b[k]: continue
    ratio=Fraction(int(a[k]),int(b[k]))
    delta=tuple(Fraction(int(v))-ratio*int(w) for v,w in zip(a,b))
    nz=[k for k,v in enumerate(delta) if v]
    if not nz: continue
    # Normalize nonzero residuals to an exact canonical direction.
    p=abs(delta[nz[0]])
    key=tuple(v/p for v in delta)
    patterns[key]+=1
    records.append((i,int(j),float(dist[i,j]),str(ratio),nz,key))
print("nonzero residual patterns",len(patterns))
for key,num in patterns.most_common(12):
    terms=[(h["labels"][k],str(v)) for k,v in enumerate(key) if v]
    print("count",num,"terms",terms[:35],"total terms",len(terms))
print("first records:",[(i,j,d,r,len(nz)) for i,j,d,r,nz,key in records[:20]])
pickle.dump(dict(records=records,patterns=patterns,nearest=nearest),
            open("/work/l2_residuals.pkl","wb"))
# Inspect first-layer interval bounds closest to being stable.
h1=R["history"][0]
arr=[]
for g,rep in enumerate(h1["reps"]):
    rad=sum(abs(v) for v in rep[1:])
    arr.append(((rep[0]-rad)/(2*rad) if rad else 0,g,rep[0],rad))
print("L1 groups nearest always-positive:",sorted(arr,reverse=True)[:12])
print("L1 groups nearest always-zero:",sorted(arr)[:12])
