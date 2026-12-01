# WHY: Refine the MILP's optimal region by LP and certify its optimum with exact rational primal/dual arithmetic.
import pickle, numpy as np, sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

D=pickle.load(open("/work/lp_reduced.pkl","rb"))
M=pickle.load(open("/work/milp.pkl","rb"))
n=len(D["bounds"])
pattern={j:int(round(M["result"].x[n+t])) for t,j in enumerate(M["rel"])}
aff={i:{i:F(1)} for i in range(12)}
def addto(out,e,s=F(1)):
    for j,a in e.items():
        v=out.get(j,F(0))+s*a
        if v:out[j]=v
        elif j in out:del out[j]
def expand(e):
    out={}
    for j,a in e.items():
        if j==-1:addto(out,{-1:a})
        else:addto(out,aff[j],a)
    return out
Ar=[];br=[];labels=[]
for j in M["rel"]:
    e=expand(D["nodes"][j])
    sign=-1 if pattern[j] else 1
    row=[sign*e.get(i,F(0)) for i in range(12)]
    b=-sign*e.get(-1,F(0))
    if any(row):
        scale=max(abs(v) for v in row)
        Ar.append([v/scale for v in row]);br.append(b/scale);labels.append(("relu",j))
    else:
        assert b>=0,("infeasible branch",j,b)
    aff[j]=e if pattern[j] else {}
out=expand(D["output"])
for i in range(12):
    for sign in [-1,1]:
        row=[F(0)]*12;row[i]=F(sign)
        Ar.append(row);br.append(F(1));labels.append(("box",i,sign))
c=[out.get(i,F(0)) for i in range(12)]
res=linprog(-np.array(list(map(float,c))),A_ub=np.array(Ar,dtype=float),
            b_ub=np.array(br,dtype=float),bounds=[(None,None)]*12,method="highs",
            options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
assert res.success,res.message
print("Region LP witness:",res.x)
print("Region LP maximum:",-res.fun+float(out.get(-1,0)))
# Recover an exact LP vertex from active linear constraints.
slacks=np.array(br,dtype=float)-np.array(Ar,dtype=float)@res.x
selected=[];rank=0
for t in np.argsort(abs(slacks)):
    if abs(slacks[t])>1e-7:break
    mat=sp.Matrix([Ar[k] for k in selected+[int(t)]])
    rk=mat.rank()
    if rk>rank:selected.append(int(t));rank=rk
    if rank==12:break
assert rank==12,rank
X=sp.Matrix([Ar[k] for k in selected]).inv()*sp.Matrix([br[k] for k in selected])
x=[F(int(a.p),int(a.q)) for a in X]
violations=[(k,sum(a*v for a,v in zip(row,x))-b)
            for k,(row,b) in enumerate(zip(Ar,br)) if sum(a*v for a,v in zip(row,x))>b]
assert not violations,violations
maximum=out.get(-1,F(0))+sum(a*v for a,v in zip(c,x))
# Exact upper certificate for the entire chosen activation region.
support=[i for i,d in enumerate(res.ineqlin.marginals) if d < -1e-8]
S=sp.Matrix([Ar[i] for i in support])
lam=S.T.gauss_jordan_solve(sp.Matrix(c))[0]
assert all(v>=0 for v in lam),lam
assert S.T*lam==sp.Matrix(c)
dual_value=sp.Rational(out.get(-1,F(0)))+sum(lam[t]*sp.Rational(br[i]) for t,i in enumerate(support))
assert dual_value==sp.Rational(maximum),(dual_value,maximum)
print("Exact maximiser:",[str(v) for v in x])
print("Exact region maximum:",maximum,"=",float(maximum))
print("Exact primal feasibility and region dual optimality: verified")
print("Global MILP bound minus exact region optimum:",
      -M["result"].mip_dual_bound+float(D["output"].get(-1,0))-float(maximum))
np.save("/work/maximiser.npy",np.array([list(map(float,x))],dtype=np.float64))
np.savez("/work/answer.npz",maximiser=np.array(list(map(float,x)),dtype=np.float64),
         maximum=np.array([float(maximum)],dtype=np.float64))
pickle.dump(dict(x=x,maximum=maximum,pattern=pattern,A=Ar,b=br,c=c,
                 constant=out.get(-1,F(0)),dual_support=support,dual=lam),
            open("/work/region_certificate.pkl","wb"))
