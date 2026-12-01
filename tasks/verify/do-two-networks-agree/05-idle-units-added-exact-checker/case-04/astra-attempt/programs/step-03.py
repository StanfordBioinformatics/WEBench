# WHY: Align symbolic pre-activations and inspect exact coefficient differences; this uses weights only.
import numpy as np, pickle
from fractions import Fraction
from collections import Counter
d=pickle.load(open("/work/symbolic.pkl","rb"))
for l in (1,2):
    Z=d["records"][l]["Z"]
    ia=np.where(d["kinds"]["A"][l]==2)[0]
    ib=np.where(d["kinds"]["B"][l]==2)[0]
    a=np.array(Z["A"][ia],dtype=float); b=np.array(Z["B"][ib],dtype=float)
    an=a/np.linalg.norm(a,axis=1)[:,None]; bn=b/np.linalg.norm(b,axis=1)[:,None]
    cos=an@bn.T
    best=cos.argmax(axis=1)
    counts=Counter(); support=Counter(); details=[]
    for j,i in enumerate(ia):
        k=ib[best[j]]
        za=Z["A"][i]; zb=Z["B"][k]
        p=np.argmax(np.abs(np.array(zb,dtype=float)))
        r=Fraction(int(za[p]),int(zb[p]))
        delta=[(t,int(va)*r.denominator-int(vb)*r.numerator) for t,(va,vb) in enumerate(zip(za,zb)) if int(va)*r.denominator!=int(vb)*r.numerator]
        counts[len(delta)]+=1
        support.update(t for t,v in delta)
        if delta: details.append((int(i),int(k),float(cos[j,best[j]]),str(r),delta))
    print("Layer",l+1,"residual sizes:",counts)
    print("most common differing columns:",support.most_common(25))
    print("example alignments:",details[:10])
print("Layer1 groups with large constant/input ratio or sparse inputs:")
for g,gd in enumerate(d["metadata"][0]):
    v=gd["expr"]
    nnz=sum(t!=0 for t in v[1:])
    ratio=abs(v[0])/sum(abs(t) for t in v[1:]) if nnz else np.inf
    if ratio>.8 or nnz<=3:
        print(g,"expr",v,"u",gd["upper"],"members",gd["members"])
