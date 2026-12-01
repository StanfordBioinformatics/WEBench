# WHY: Compute exact-domain maxima by enumerating positive-hinge signs; negative hinges are represented by their exact convex epigraphs.
import numpy as np, itertools, json
from scipy.optimize import linprog
z=np.load('/work/source_weights.npz'); c=np.load('/work/canonical.npz'); r=np.load('/work/relaxation.npz')
C,D,R=c['C'],c['D'],c['R']; lo,hi=z['lo'],z['hi']
candidates=np.flatnonzero(np.sum(C>0,axis=1)<=8)
results={}
for j in candidates:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    best=-np.inf; bestbits=None; certs=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        n=12+len(neg)
        aff=D[j].copy()
        for k,v in zip(pos,bits):
            if v: aff+=C[j,k]*R[k]
        A=[]; b=[]
        for k,v in zip(pos,bits):
            row=np.zeros(n); row[:12]=(-1 if v else 1)*R[k,:12]
            A.append(row); b.append((1 if v else -1)*R[k,-1])
        for t,k in enumerate(neg):
            row=np.zeros(n); row[:12]=R[k,:12]; row[12+t]=-1
            A.append(row); b.append(-R[k,-1])
        obj=-np.r_[aff[:12],C[j,neg]]
        res=linprog(obj,A_ub=A,b_ub=b,bounds=list(zip(lo,hi))+[(0,None)]*len(neg),method='highs')
        if res.status==2: continue
        assert res.success,res.message
        val=-res.fun+aff[-1]
        certs.append((bits,float(val)))
        if val>best: best=val; bestbits=bits
    results[int(j)]={"max":float(best),"bits":bestbits,"positive_hinges":pos.tolist(),"region_bounds":certs}
    print("row",j,"global maximum",best,"positive count",len(pos),"best signs",bestbits,flush=True)
with open('/work/sparse_row_maxima.json','w') as f: json.dump(results,f)
print("dead", [j for j,v in results.items() if v['max']<=0])
print("near direction pairs:")
V=R[:,:12]/np.linalg.norm(R[:,:12],axis=1)[:,None]
for i in range(len(R)):
    for j in range(i+1,len(R)):
        dot=V[i]@V[j]
        if abs(dot)>.999: print(i,j,dot)
print("remaining forms",R[46:])
