# WHY: Compute certified-form full-domain LP relaxations to tighten MILP big-M bounds.
import numpy as np, pickle, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
S=pickle.load(open("/work/symbolic.pkl","rb"))
ids=list(range(1,13))+sorted(S["live"])
idx={j:i for i,j in enumerate(ids)}
n=len(ids)
rows=[]; rhs=[]
vb=[(-1.,1.) for _ in range(12)]+[(0.,float(S["bounds"][j][1])) for j in ids[12:]]
tight={}
t0=time.time()
for count,j in enumerate(ids[12:]):
    e=S["nodes"][j]["expr"]
    c=np.zeros(n)
    for t,v in e.items():
        if t: c[idx[t]]=float(v)
    b=float(e.get(0,0))
    A=csr_matrix(np.array(rows)) if rows else None
    bb=np.array(rhs) if rows else None
    opts={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}
    rlo=linprog(c,A_ub=A,b_ub=bb,bounds=vb,method="highs",options=opts)
    rhi=linprog(-c,A_ub=A,b_ub=bb,bounds=vb,method="highs",options=opts)
    assert rlo.success and rhi.success, (j,rlo.message,rhi.message)
    margin=2e-8*(1+max(abs(rlo.fun+b),abs(-rhi.fun+b)))
    lo=max(float(S["nodes"][j]["lo"]),rlo.fun+b-margin)
    hi=min(float(S["nodes"][j]["hi"]),-rhi.fun+b+margin)
    tight[j]=(lo,hi)
    vb[idx[j]]=(max(0.,lo),max(0.,hi))
    r=c.copy(); r[idx[j]]-=1
    rows.append(r);rhs.append(-b) # preactivation <= r
    if hi<=0:
        vb[idx[j]]=(0.,0.)
    elif lo>=0:
        rows.append(-r);rhs.append(b) # r <= preactivation
    else:
        alpha=hi/(hi-lo)
        r=-alpha*c; r[idx[j]]+=1
        rows.append(r);rhs.append(alpha*(b-lo))
    if count%20==0:
        print("bounded",count+1,"nodes; elapsed",round(time.time()-t0,2))
c=np.zeros(n)
for t,v in S["out"].items():
    if t: c[idx[t]]=float(v)
const=float(S["out"].get(0,0))
res=linprog(-c,A_ub=csr_matrix(np.array(rows)),b_ub=np.array(rhs),
            bounds=vb,method="highs",options=opts)
print("Whole-box LP output upper bound:",-res.fun+const)
print("Bounds range",min(l for l,u in tight.values()),max(u for l,u in tight.values()))
print("Unstable",sum(l<0<u for l,u in tight.values()),"of",len(tight))
print("Final-layer preactivation bounds:")
for j in ids[12:]:
    if S["nodes"][j]["layer"]==6:
        print(j,tight[j])
pickle.dump({"ids":ids,"idx":idx,"tight":tight,"vb":vb,"c":c,"const":const},
            open("/work/lp_bounds.pkl","wb"))
