# WHY: Solve the exact ReLU disjunction model over the whole box for a counterexample; only the solver produces input/activation witnesses.
import numpy as np,pickle,time
from scipy import sparse
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open("/work/milp_model.pkl","rb"))
N=m["N"];E,b,L,U=m["E"],m["b"],m["L"],m["U"]
amb=[r for r in range(len(U)) if L[r]<0<U[r]]
flags={r:N+j for j,r in enumerate(amb)}
nv=N+len(amb)
aa=[];bb=[]
# ReLU lower constraints and binary upper constraints.
for r in range(len(U)):
    j=16+r
    v=np.zeros(nv);v[:N]=E[r];v[j]-=1
    aa.append(v);bb.append(-b[r])
    if r in flags:
        f=flags[r]
        v=np.zeros(nv);v[j]=1;v[f]=-U[r]
        aa.append(v);bb.append(0.)
        v=np.zeros(nv);v[:N]=-E[r];v[j]+=1;v[f]=-L[r]
        aa.append(v);bb.append(b[r]-L[r])
    elif L[r]>=0:
        v=np.zeros(nv);v[:N]=-E[r];v[j]+=1
        aa.append(v);bb.append(b[r])
for ca,cb,k,ub in m["delta2"]:
    if ca-16 in flags and cb-16 in flags:
        v=np.zeros(nv);v[flags[cb-16]]=1;v[flags[ca-16]]=-1
        aa.append(v);bb.append(0.)
A=sparse.csr_matrix(np.array(aa))
A=sparse.vstack([A,sparse.hstack([m["C"],sparse.csr_matrix((len(m["cb"]),len(amb)))])],format="csc")
rhs=np.r_[bb,m["cb"]]
lb=np.r_[-np.ones(16),np.zeros(N-16+len(amb))]
ub=np.r_[np.ones(16),U,np.ones(len(amb))]
integrality=np.r_[np.zeros(N),np.ones(len(amb))]
out=np.r_[m["obj"],np.zeros(len(amb))]
data={"A":A,"rhs":rhs,"lb":lb,"ub":ub,"integrality":integrality,"out":out,"const":m["objconst"],"flags":flags}
with open("/work/milp_ready.pkl","wb") as f:pickle.dump(data,f)
target=1.25
AA=sparse.vstack([A,sparse.csr_matrix(-out.reshape(1,-1))],format="csc")
rr=np.r_[rhs,m["objconst"]-target]
tic=time.time()
res=milp(np.zeros(nv),integrality=integrality,bounds=Bounds(lb,ub),
         constraints=LinearConstraint(AA,-np.inf,rr),
         options={"time_limit":240.,"presolve":True,"mip_rel_gap":0.,"threads":2})
print("seconds",time.time()-tic,"status",res.status,res.message)
print("nodes",getattr(res,"mip_node_count",None),"gap",getattr(res,"mip_gap",None))
if res.x is not None:
    print("solver discrepancy expression",out@res.x+m["objconst"])
    print("x",res.x[:16])
    np.save("/work/milp_witness.npy",res.x[:16].reshape(1,16))
with open("/work/milp_result.pkl","wb") as f:pickle.dump(res,f)
