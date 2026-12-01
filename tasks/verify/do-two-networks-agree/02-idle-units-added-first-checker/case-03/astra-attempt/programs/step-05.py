# WHY: Encode the symbolic ReLU equations as a full-domain MILP and seek a certified-feasible output difference, without running a network.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

s=np.load("/work/algebra_state.npz")
D=len(s["A_output"])
sym=[*range(1,17)]
groups=[]
for l in range(1,4):
    for k,e in enumerate(s[f"refs{l}"]):
        j=17+(l-1)*512+k
        sym.append(j)
        groups.append((l,k,j,e))
sym=np.array(sym)
ncont=len(sym)
ng=len(groups)
index={int(j):i for i,j in enumerate(sym)}
nv=ncont+ng
lb=np.r_[np.full(16,-1.),np.zeros(ncont-16),np.zeros(ng)]
ub=np.r_[np.ones(16),s["hi3"][sym[16:]],np.ones(ng)]
rr=[];cc=[];vv=[];cl=[];cu=[]
def row(d,lower=-np.inf,upper=np.inf):
    r=len(cl)
    for j,v in d.items():
        if v:
            rr.append(r);cc.append(j);vv.append(v)
    cl.append(lower);cu.append(upper)

for t,(l,k,j,e) in enumerate(groups):
    lows=s[f"lo{l-1}"] if l>1 else s["lo0"]
    highs=s[f"hi{l-1}"] if l>1 else s["hi0"]
    L=float(np.maximum(e,0)@lows+np.minimum(e,0)@highs)
    U=float(np.maximum(e,0)@highs+np.minimum(e,0)@lows)
    assert L<0<U
    yi=index[j]; zi=ncont+t
    d={index[int(q)]:-float(e[q]) for q in np.flatnonzero(e[1:])+1}
    d[yi]=1.
    row(d,lower=float(e[0]))
    d2=d.copy();d2[zi]=-L
    row(d2,upper=float(e[0]-L))
    row({yi:1.,zi:-U},upper=0.)
diff=s["A_output"]-s["B_output"]
row({index[int(q)]:float(diff[q]) for q in np.flatnonzero(diff[1:])+1},
    lower=float(2.-diff[0]))
M=coo_matrix((vv,(rr,cc)),shape=(len(cl),nv)).tocsc()
np.savez("/work/milp_model.npz",data=M.data,indices=M.indices,indptr=M.indptr,
         shape=np.array(M.shape),cl=np.array(cl),cu=np.array(cu),
         lb=lb,ub=ub,integrality=np.r_[np.zeros(ncont),np.ones(ng)],sym=sym)
print("MILP:",nv,"variables;",ng,"binary variables;",len(cl),"constraints;",M.nnz,"coefficients")
result=milp(np.zeros(nv),integrality=np.r_[np.zeros(ncont),np.ones(ng)],
            bounds=Bounds(lb,ub),constraints=LinearConstraint(M,cl,cu),
            options={"time_limit":120.,"mip_rel_gap":0.,"presolve":True})
print("Status:",result.status,result.message)
if result.x is not None:
    print("Solver-reported objective:",result.fun)
    print("Witness input:",result.x[:16])
    np.save("/work/milp_solution.npy",result.x)
    np.save("/work/witness.npy",np.clip(result.x[:16],-1,1))
