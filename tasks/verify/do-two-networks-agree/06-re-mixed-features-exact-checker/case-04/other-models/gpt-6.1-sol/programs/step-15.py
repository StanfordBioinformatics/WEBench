# WHY: Add exact inequalities for paired ReLUs and search a restricted activation-region union for a >1 discrepancy witness.
import numpy as np, pickle, math, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, vstack
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
T3=pickle.load(open("/work/pairs3.pkl","rb"))
m=pickle.load(open("/work/milp_model.pkl","rb"))
Ls=S["layers"]; ns=m["ns"]; starts=m["start"]; sc=m["sc"]
bmap={};j=m["base_nv"]
for ell,bb in enumerate(m["prebounds"]):
    for k,(lo,hi) in enumerate(bb):
        if lo<0<hi:
            bmap[ell,k]=j;j+=1
assert j==len(m["obj"])
rows=[];los=[];his=[]
def add(row,lo=-np.inf,hi=np.inf):
    rows.append({int(j):float(v) for j,v in row.items() if v})
    los.append(float(lo));his.append(float(hi))
def merge(row,j,v):row[j]=row.get(j,0.)+v
E1=np.array(Ls[0]["es"],dtype=float);n1=len(E1)
lb1=E1[:,0]-abs(E1[:,1:]).sum(axis=1);ub1=E1[:,0]+abs(E1[:,1:]).sum(axis=1)
alpha=ub1/(ub1-lb1)
A1=np.r_[np.c_[E1[:,1:],-np.eye(n1)],np.c_[-alpha[:,None]*E1[:,1:],np.eye(n1)]]
bb1=np.r_[-E1[:,0],alpha*(E1[:,0]-lb1)]
bounds=[(-1,1)]*16+[(0,u) for u in ub1]
D2={}
for ka,kb,r,diff,c in T["pairs"]:
    assert (1,ka) in bmap and (1,kb) in bmap
    da=bmap[1,ka];db=bmap[1,kb]
    add({da:1,db:-1},lo=0,hi=0)
    va=starts[1]+ka;vb=starts[1]+kb
    delta=np.zeros(16+n1)
    for t,v in diff: delta[t-1]=float(v)
    eg=np.array(Ls[1]["es"][kb],dtype=float)
    rr=linprog(-delta,A_ub=np.r_[A1,-eg[None,1:]],b_ub=np.r_[bb1,eg[0]],
               bounds=bounds,method="highs")
    assert rr.success
    dactive=math.ceil(-rr.fun+1e-5)/64.
    dglobal=(delta[16:]*ub1).sum()/64.
    D2[ka]=dactive
    add({va:1,vb:-1,da:-dactive},hi=0)
    row={va:1,vb:-1,da:-dglobal}
    for t,v in diff:merge(row,t-1,-float(v)*sc[t-1]/64.)
    add(row,lo=-dglobal)
D3=[]
width=17+ns[0]
for ka,kb,r,diff,c in T3["pairs3"]:
    da=bmap[2,ka];db=bmap[2,kb]
    add({da:1,db:-1},lo=0,hi=0)
    va=starts[2]+ka;vb=starts[2]+kb
    e=Ls[2]["es"][ka]
    dz={}
    low=up=0.
    for a,b,rr,dd,cos in T["pairs"]:
        coef=float(e[width+a])/64.
        merge(dz,starts[1]+a,coef)
        merge(dz,starts[1]+b,-coef)
        if coef>=0:up+=coef*D2[a]
        else:low+=coef*D2[a]
    D3.append((low,up))
    add({va:1,vb:-1,da:-up},hi=0)
    add({va:1,vb:-1,da:-low},lo=0)
    row={va:1,vb:-1,da:-up}
    for t,v in dz.items():merge(row,t,-v)
    add(row,lo=-up)
    row={va:1,vb:-1,da:-low}
    for t,v in dz.items():merge(row,t,-v)
    add(row,hi=-low)
ri=[];ci=[];vv=[]
for i,row in enumerate(rows):
    for j,v in row.items():ri.append(i);ci.append(j);vv.append(v)
extra=csr_matrix((vv,(ri,ci)),shape=(len(rows),len(m["obj"])))
MM=vstack([m["M"],extra],format="csr")
ll=np.r_[m["lo"],los];uu=np.r_[m["hi"],his]
aug=dict(m, M=MM,lo=ll,hi=uu,bmap=bmap,D2=D2,D3=D3)
pickle.dump(aug,open("/work/milp_linked.pkl","wb"))
print("D2 active bounds range",min(D2.values()),max(D2.values()),"D3 largest",np.max(np.abs(D3)))
print("linked model",MM.shape,MM.nnz,flush=True)
# Feasibility of a strictly positive discrepancy; no input evaluations are performed.
MF=vstack([MM,csr_matrix(m["obj"][None,:])],format="csr")
r=milp(np.zeros(len(m["obj"])),integrality=m["integrality"],bounds=Bounds(m["vl"],m["vu"]),
       constraints=LinearConstraint(MF,np.r_[ll,1.05],np.r_[uu,np.inf]),
       options={"time_limit":150.,"disp":True})
print("status",r.status,r.message)
if r.x is not None:
    np.save("/work/milp_candidate.npy",np.clip(r.x[:16],-1,1)[None,:])
    print("Saved MILP witness coordinates:",r.x[:16])
else:print("No solver witness.")
