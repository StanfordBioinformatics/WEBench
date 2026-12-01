# WHY: Build global LP bounds and an exact ReLU MILP over [-1,1]^12, then maximize its output.
import numpy as np, pickle, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

S=pickle.load(open("/work/symbolic.pkl","rb"))
ids=list(range(1,13))+sorted(S["needed"])
ix={j:i for i,j in enumerate(ids)}
n=len(ids)
lo=np.array([-1.]*12+[0.]*(n-12))
hi=np.array([1.]*12+[np.inf]*(n-12))
rows=[]; rhs=[]; ab={}
def vec(p):
    v=np.zeros(n)
    for j,a in p.items():
        if j: v[ix[j]]=float(a)
    return v,float(p.get(0,0))
def lp(c):
    return linprog(c,A_ub=np.asarray(rows) if rows else None,
                   b_ub=np.asarray(rhs) if rows else None,
                   bounds=list(zip(lo,hi)),method="highs",
                   options={"dual_feasibility_tolerance":1e-9,
                            "primal_feasibility_tolerance":1e-9})
for j in ids[12:]:
    v,c=vec(S["atoms"][j]["q"])
    r1=lp(v); r2=lp(-v)
    assert r1.success and r2.success, (j,r1.message,r2.message)
    l=r1.fun+c; u=-r2.fun+c
    eps=1e-9*(1+max(abs(l),abs(u)))
    l-=eps; u+=eps
    ab[j]=(l,u)
    e=np.zeros(n); e[ix[j]]=1
    hi[ix[j]]=max(0,u)
    if u<=0:
        hi[ix[j]]=0
    elif l>=0:
        rows.extend([e-v,v-e]); rhs.extend([c,-c])
        lo[ix[j]]=l
    else:
        rows.append(v-e); rhs.append(-c)
        alpha=u/(u-l)
        rows.append(e-alpha*v); rhs.append(alpha*(c-l))
    print("atom",j,"layer",S["atoms"][j]["layer"],"bounds",l,u)

# Add one binary per ambiguous atom.
amb=[j for j in ids[12:] if ab[j][0]<0<ab[j][1]]
bi={j:n+i for i,j in enumerate(amb)}
N=n+len(amb)
R=[]; L=[]; U=[]
for j in ids[12:]:
    v,c=vec(S["atoms"][j]["q"])
    v=np.pad(v,(0,len(amb)))
    e=np.zeros(N);e[ix[j]]=1
    l,u=ab[j]
    if u<=0: continue
    if l>=0:
        R.append(e-v); L.append(c); U.append(c)
    else:
        R.append(e-v); L.append(c); U.append(np.inf)
        a=e.copy();a[bi[j]]=-u
        R.append(a); L.append(-np.inf); U.append(0)
        a=e-v;a[bi[j]]=-l
        R.append(a);L.append(-np.inf);U.append(c-l)
obj,constant=vec(S["out"])
cost=-np.pad(obj,(0,len(amb)))
LB=np.r_[lo,np.zeros(len(amb))]
UB=np.r_[hi,np.ones(len(amb))]
integrality=np.r_[np.zeros(n),np.ones(len(amb))]
model={"ids":ids,"ix":ix,"n":n,"ab":ab,"amb":amb,"bi":bi,"c":cost,
       "constant":constant,"lb":LB,"ub":UB,"integrality":integrality,
       "A":np.array(R),"L":np.array(L),"U":np.array(U)}
pickle.dump(model,open("/work/milp_model.pkl","wb"))
print("MILP variables",N,"binaries",len(amb),"constraints",len(R),flush=True)
start=time.time()
res=milp(cost,integrality=integrality,bounds=Bounds(LB,UB),
         constraints=LinearConstraint(csr_matrix(R),L,U),
         options={"time_limit":180,"mip_rel_gap":1e-10,"presolve":True,
                  "mip_feasibility_tolerance":1e-9,"threads":2})
print("elapsed",time.time()-start)
print(res)
if res.x is not None:
    print("candidate maximum",constant-res.fun)
    print("maximiser",res.x[:12])
    np.savez("/work/milp_result.npz",x=res.x,maximum=[constant-res.fun],
             upper=[constant-res.mip_dual_bound])
