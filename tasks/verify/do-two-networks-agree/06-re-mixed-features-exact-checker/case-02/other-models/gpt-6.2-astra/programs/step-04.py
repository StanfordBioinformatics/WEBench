# WHY: Locate differences between layer-2 coefficient rows and inspect the defining bounds of potentially relevant layer-1 groups.
import pickle, numpy as np
from fractions import Fraction as Q
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
l=2
A,B=(log[l]['Z'][N] for N in "AB")
fl=lambda X: np.array(X,dtype=np.float64)
gs1=len(log[2]['hi'])-17
# Rank layer-1 expressions by their upper bound relative to total variable-coefficient width.
items=[]
for g in range(gs1):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    a=log[1]['Z']['A'][i]; v=sum(abs(t) for t in a[1:]); b=a[0]
    items.append((float(Q(v+b,v)),g,i,float(Q(b,log[1]['zd'])),float(Q(v,log[1]['zd']))))
print("smallest relative upper bounds, with g, row, bias, L1 norm:",sorted(items)[:12])
print("layer-2 dims",A.shape,"nnz ranges",*[np.percentile(np.count_nonzero(z,axis=1),[0,10,50,90,100]) for z in (A,B)])
# Find best positive-proportional pairs allowing some disagreements. Sample informative columns to nominate ratios.
shared=set(G['A'][1,K['A'][1]==2])&set(G['B'][1,K['B'][1]==2])
As=[i for i in range(256) if K['A'][1,i]==2 and G['A'][1,i] not in shared]
Bs=[i for i in range(256) if K['B'][1,i]==2 and G['B'][1,i] not in shared]
results=[]
for i in As:
    a=A[i]
    best=None
    for j in Bs:
        b=B[j]
        ix=np.flatnonzero((a*b)>0)
        if len(ix)==0: continue
        ratios=Counter(Q(a[t],b[t]) for t in ix[::max(1,len(ix)//10)])
        for r,count in ratios.most_common(2):
            nz=np.flatnonzero(a*r.denominator-b*r.numerator)
            if best is None or len(nz)<best[0]:
                best=(len(nz),j,r,nz)
    if best is not None: results.append((i,*best))
print("best disagreement counts",Counter(t[1] for t in results))
print("most common residual columns",Counter(c for _,_,_,_,nz in results for c in nz).most_common(25))
for i,n,j,r,nz in results[:12]:
    print(i,j,r,n,"mismatch at",nz[:15])
