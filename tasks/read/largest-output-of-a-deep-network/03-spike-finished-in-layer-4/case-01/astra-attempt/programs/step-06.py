# WHY: Globally maximize the exact reduced ReLU model over the full input box using MILP.
import numpy as np, pickle, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
D=np.load("/work/model.npz")
P=D["P"];B=D["B"];obj=D["obj"];lo=D["lo"];hi=D["hi"]
n=len(obj);m=len(B)
unstable=[t for t in range(m) if lo[t]<0<hi[t]]
bp={t:n+j for j,t in enumerate(unstable)}
N=n+len(unstable)
vl=np.r_[D["vl"],np.zeros(len(unstable))]
vu=np.r_[D["vu"],np.ones(len(unstable))]
rows=[];rhs=[]
for t in range(m):
    h=12+t;a=P[t];b=B[t];l=lo[t];u=hi[t]
    r=np.zeros(N);r[:n]=a;r[h]-=1
    rows.append(r);rhs.append(-b)
    if u<=0:
        vu[h]=0
    elif l>=0:
        rows.append(-r);rhs.append(b)
    else:
        r=np.zeros(N);r[h]=1;r[bp[t]]=-u
        rows.append(r);rhs.append(0)
        r=np.zeros(N);r[:n]=-a;r[h]+=1;r[bp[t]]=-l
        rows.append(r);rhs.append(b-l)
c=np.r_[-obj,np.zeros(len(unstable))]
integrality=np.r_[np.zeros(n),np.ones(len(unstable))]
A=np.array(rows);ub=np.array(rhs)
print("MILP variables",N,"binary",len(unstable),"constraints",len(rows),flush=True)
start=time.time()
res=milp(c,integrality=integrality,bounds=Bounds(vl,vu),
         constraints=LinearConstraint(csc_matrix(A),-np.inf,ub),
         options={"time_limit":240,"mip_rel_gap":1e-10,"presolve":True})
print("seconds",time.time()-start)
print(res)
if res.x is not None:
    print("MAXIMUM",float(D["constant"])-res.fun)
    print("WITNESS",repr(res.x[:12]))
    print("max inequality residual",float(np.max(A@res.x-ub)))
    np.savez("/work/milp_result.npz",solution=res.x,maximum=np.array([float(D["constant"])-res.fun]),
             unstable=np.array(unstable),A=A,ub=ub,vl=vl,vu=vu)
pickle.dump(res,open("/work/milp_result.pkl","wb"))
