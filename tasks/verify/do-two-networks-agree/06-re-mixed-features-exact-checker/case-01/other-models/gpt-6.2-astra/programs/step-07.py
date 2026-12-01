# WHY: Obtain global optima and witnesses for the layer-2 pair gaps by a finite decomposition into linear programs on X.
import numpy as np,pickle
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f:E,U,delta,D,ans=pickle.load(f)
with open("/work/global_lp.pkl","rb") as f:_,_,pairs=pickle.load(f)
p=np.array(E[0],float); r=np.array(E[1],int)
A=np.c_[p[:,1:],-np.eye(len(p)),np.zeros(len(p))]
rhs=-p[:,0]
bounds=[(-1,1)]*16+[(0,None)]*len(p)+[(None,None)]
c=np.zeros(17+len(p)); c[-1]=-1
results=[]
print("pairs bijective",len(pairs)==len(set(pairs.values())))
for ai,bi in pairs.items():
    dr=r[ai]-r[bi]
    assert np.all(dr[:17]==0) and np.all(dr>=0) and np.all(r[ai,17:]<0)
    penal=dr[17:]
    inds=np.flatnonzero(penal)
    h=np.r_[-r[ai,1:],1.] # q <= z_A
    L=np.vstack((A,h,np.zeros_like(h)))
    b=np.r_[rhs,r[ai,0],0.]
    L[-1,-1]=1.
    best=(0.,None,None)
    for mask in range(1,1<<len(inds)):
        S=inds[[i for i in range(len(inds)) if mask&(1<<i)]]
        af=penal[S]@p[S]
        L[-1,:16]=-af[1:]
        b[-1]=af[0]
        res=linprog(c,A_ub=L,b_ub=b,bounds=bounds,method="highs")
        assert res.success,res.message
        if -res.fun>best[0]:
            best=(-res.fun,res.x[:16].copy(),mask)
    results.append((best[0],ai,bi,best[1],best[2]))
results.sort(key=lambda t:-t[0])
print("max gap: positive count",sum(t[0]>1.e-8 for t in results))
print("largest 30",[(z,int(a),int(b)) for z,a,b,x,m in results[:30]])
with open("/work/gap_lp.pkl","wb") as f:pickle.dump(results,f)
