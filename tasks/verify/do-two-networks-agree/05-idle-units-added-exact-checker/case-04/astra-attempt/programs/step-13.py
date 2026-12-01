# WHY: Define a partial activation region from a global LP witness and tighten bounds throughout that region; no pointwise network evaluation is performed.
import numpy as np,pickle,time
from scipy.optimize import linprog
from scipy import sparse
m=pickle.load(open("/work/milp_model.pkl","rb"))
E,b=m["E"],m["b"];L=m["L"].copy();U=m["U"].copy()
n1=m["starts"][1]; nr1=n1-16;n2=m["starts"][2];nr2=n2-16
def relax(nrows,nvars):
    aa=[];bb=[]
    for r in range(nrows):
        e=E[r,:nvars];j=16+r;lo=L[r];up=U[r]
        v=e.copy();v[j]-=1;aa.append(v);bb.append(-b[r])
        if up<=0:
            v=np.zeros(nvars);v[j]=1;aa.append(v);bb.append(0.)
        elif lo>=0:
            v=-e.copy();v[j]+=1;aa.append(v);bb.append(b[r])
        else:
            q=up/(up-lo);v=-q*e;v[j]+=1
            aa.append(v);bb.append(q*(b[r]-lo))
    return sparse.csr_matrix(np.array(aa)),np.array(bb)
# Positive epigraph objective: its optimum returns exact first-layer ReLUs.
A=sparse.csr_matrix(np.c_[E[:nr1,:16],-np.eye(nr1)])
objective=np.r_[np.zeros(16),np.ones(nr1)]
seed=linprog(objective,A_ub=A,b_ub=-b[:nr1],
             bounds=[(-1,1)]*16+[(0,u) for u in U[:nr1]],method="highs")
assert seed.success
positive=seed.x[16:]
negative=seed.ineqlin.residual
confidence=positive+negative
free=set(np.argsort(confidence)[:64].tolist())
fix={}
for r in range(nr1):
    if r not in free:
        fix[r]=1 if positive[r]>negative[r] else 0
        if fix[r]:L[r]=max(L[r],0)
        else:U[r]=0
print("Fixed first-layer phases:",len(fix),"free",len(free))
tic=time.time()
A1,rhs1=relax(nr1,n1)
bounds1=[(-1,1)]*16+[(0,u) for u in U[:nr1]]
for r in range(nr1):
    c=E[r,:n1]
    low=linprog(c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    high=linprog(-c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    assert low.success and high.success
    L[r]=max(L[r],b[r]+low.fun-1e-9)
    U[r]=min(U[r],max(0,b[r]-high.fun+1e-9))
A1,rhs1=relax(nr1,n1)
bounds1=[(-1,1)]*16+[(0,u) for u in U[:nr1]]
for r in range(nr1,nr2):
    c=E[r,:n1]
    low=linprog(c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    high=linprog(-c,A_ub=A1,b_ub=rhs1,bounds=bounds1,method="highs")
    assert low.success and high.success
    L[r]=max(L[r],b[r]+low.fun-1e-9)
    U[r]=min(U[r],max(0,b[r]-high.fun+1e-9))
print("Prefix bound seconds",time.time()-tic)
print("Ambiguous counts by layer1/2",np.sum((L[:nr1]<0)&(U[:nr1]>0)),np.sum((L[nr1:nr2]<0)&(U[nr1:nr2]>0)))
A2,rhs2=relax(nr2,n2)
cut2=3*len(m["delta2"])
A2=sparse.vstack([A2,m["C"][:cut2,:n2]],format="csr");rhs2=np.r_[rhs2,m["cb"][:cut2]]
bounds2=[(-1,1)]*16+[(0,u) for u in U[:nr2]]
for r in range(nr2,len(U)):
    c=E[r,:n2]
    low=linprog(c,A_ub=A2,b_ub=rhs2,bounds=bounds2,method="highs")
    high=linprog(-c,A_ub=A2,b_ub=rhs2,bounds=bounds2,method="highs")
    assert low.success and high.success
    L[r]=max(L[r],b[r]+low.fun-1e-9)
    U[r]=min(U[r],max(0,b[r]-high.fun+1e-9))
print("Total bound seconds",time.time()-tic,"ambiguous layer3",np.sum((L[nr2:]<0)&(U[nr2:]>0)))
AA,bb=relax(len(U),m["N"])
AA=sparse.vstack([AA,m["C"]],format="csr");bb=np.r_[bb,m["cb"]]
bounds=[(-1,1)]*16+[(0,u) for u in U]
for sign in (1,-1):
    res=linprog(-sign*m["obj"],A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
    assert res.success
    print("Region LP upper for sign",sign,-res.fun)
m.update(L=L,U=U,fix=fix,relaxA=AA,relaxb=bb)
with open("/work/region_model.pkl","wb") as f:pickle.dump(m,f)
