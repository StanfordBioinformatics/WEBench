# WHY: Tighten third-layer bounds using the global LP relaxation, then compute relaxation bounds for the output discrepancy.
import numpy as np,pickle,time
from scipy.optimize import linprog
from scipy import sparse
m=pickle.load(open("/work/milp_model.pkl","rb"))
E,b,L,U=m["E"],m["b"],m["L"],m["U"]
n2=m["starts"][2]; nr2=n2-16
def relaxation(nrows,nvars):
    aa=[];bb=[]
    for r in range(nrows):
        e=E[r,:nvars];j=16+r;lo=L[r];up=U[r]
        v=e.copy();v[j]-=1;aa.append(v);bb.append(-b[r])
        if up<=0:
            v=np.zeros(nvars);v[j]=1;aa.append(v);bb.append(0)
        elif lo>=0:
            v=-e.copy();v[j]+=1;aa.append(v);bb.append(b[r])
        else:
            q=up/(up-lo);v=-q*e;v[j]+=1
            aa.append(v);bb.append(q*(b[r]-lo))
    return sparse.csr_matrix(np.array(aa)),np.array(bb)
A2,rhs2=relaxation(nr2,n2)
ncut2=3*len(m["delta2"])
A2=sparse.vstack([A2,m["C"][:ncut2,:n2]],format="csr")
rhs2=np.r_[rhs2,m["cb"][:ncut2]]
bounds=[(-1,1)]*16+[(0,float(u)) for u in U[:nr2]]
print("Stable second-layer units",np.sum(U[m["ngs"][0]:nr2]<=0))
tic=time.time()
for r in range(nr2,len(U)):
    c=E[r,:n2]
    low=linprog(c,A_ub=A2,b_ub=rhs2,bounds=bounds,method="highs")
    high=linprog(-c,A_ub=A2,b_ub=rhs2,bounds=bounds,method="highs")
    assert low.success and high.success
    L[r]=max(L[r],b[r]+low.fun-1e-8)
    U[r]=min(U[r],max(0,b[r]-high.fun+1e-8))
print("LP3 seconds",time.time()-tic)
print("Layer3 bounds quantiles",np.quantile(L[nr2:],[0,.5,1]),np.quantile(U[nr2:],[0,.5,1]))
AA,bb=relaxation(len(U),m["N"])
AA=sparse.vstack([AA,m["C"]],format="csr");bb=np.r_[bb,m["cb"]]
bounds=[(-1,1)]*16+[(0,float(u)) for u in U]
xs=[]
for sign in (1,-1):
    res=linprog(-sign*m["obj"],A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
    assert res.success
    print("Relaxation upper on",sign,"*(yA-yB):",-res.fun+sign*m["objconst"])
    xs.append(res.x[:16])
m.update(L=L,U=U,relaxA=AA,relaxb=bb)
with open("/work/milp_model.pkl","wb") as f:pickle.dump(m,f)
np.save("/work/relax_points.npy",np.array(xs))
