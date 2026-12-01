# WHY: Compute global maxima exactly in formulation by enumerating positive-hinge activation regions.
import numpy as np, itertools
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz')
B,E,T=R['base'],R['E'],R['T']
m=len(B); lo,hi=D['lo'],D['hi']
targets=np.flatnonzero(np.sum(E>0,axis=1)<=6)
results={}
certs={}
for j in targets:
    pos=np.flatnonzero(E[j]>0); neg=np.flatnonzero(E[j]<0)
    best=-np.inf; branches=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits,dtype=int)
        f=T[j].copy()
        if len(pos): f += (E[j,pos]*bits)@B[pos]
        obj=np.r_[-f[:12],-E[j,neg]]
        aub=[]; bub=[]
        for n,g in enumerate(neg):
            row=np.zeros(12+len(neg)); row[:12]=B[g,:12]; row[12+n]=-1
            aub.append(row); bub.append(-B[g,-1])
        for g,bit in zip(pos,bits):
            sign=1-2*bit
            row=np.zeros(12+len(neg)); row[:12]=sign*B[g,:12]
            aub.append(row); bub.append(-sign*B[g,-1])
        aub=np.array(aub); bub=np.array(bub)
        bounds=list(zip(lo,hi))+[(0,None)]*len(neg)
        res=linprog(obj,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
        if res.success:
            val=-res.fun+f[-1]
            best=max(best,val)
            branches.append((tuple(map(int,bits)),float(val)))
        else:
            assert res.status==2, (j,res.message)
    results[int(j)]=best
    certs[int(j)]=branches
    print('row',int(j),'global maximum',best,'branches',len(branches),'positive hinges',pos.tolist())
np.savez('/work/concave_max.npz',indices=np.array(list(results)),maxima=np.array(list(results.values())))
import pickle
with open('/work/concave_branches.pkl','wb') as f: pickle.dump(certs,f)
