# WHY: Build and solve a whole-box MILP for output discrepancy, using symbolic equations, LP bounds, and valid pair inequalities.
import numpy as np, pickle, math, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
T3=pickle.load(open("/work/pairs3.pkl","rb"))
Ls=S["layers"]
E1=np.array(Ls[0]["es"],dtype=float)
n1=len(E1)
lb1=E1[:,0]-np.abs(E1[:,1:]).sum(axis=1)
ub1=E1[:,0]+np.abs(E1[:,1:]).sum(axis=1)
alpha=ub1/(ub1-lb1)
A1=np.r_[np.c_[E1[:,1:],-np.eye(n1)],
          np.c_[-alpha[:,None]*E1[:,1:],np.eye(n1)]]
b1=np.r_[-E1[:,0],alpha*(E1[:,0]-lb1)]
vbound=[(-1,1)]*16+[(0,u) for u in ub1]
l2=[];u2=[]
tic=time.time()
for e in np.array(Ls[1]["es"],dtype=float):
    a=e[1:]
    rlo=linprog(a,A_ub=A1,b_ub=b1,bounds=vbound,method="highs")
    rhi=linprog(-a,A_ub=A1,b_ub=b1,bounds=vbound,method="highs")
    assert rlo.success and rhi.success
    l2.append(math.floor(e[0]+rlo.fun-1e-5))
    u2.append(math.ceil(e[0]-rhi.fun+1e-5))
print("L2 LP tightening seconds",time.time()-tic)
l2=np.array(l2,dtype=float);u2=np.array(u2,dtype=float)
print("L2 bounds ranges",l2.min(),l2.max(),u2.min(),u2.max(),
      "newly stable",sum(l2>=0),sum(u2<=0))
ns=[len(L["es"]) for L in Ls]
start=[16,16+ns[0],16+ns[0]+ns[1]]
nv=16+sum(ns)
sc=np.r_[np.ones(16),np.ones(ns[0]),np.full(ns[1],64.),np.full(ns[2],4096.)]
vlow=[-1.]*16; vhigh=[1.]*16
rows=[];clo=[];chi=[]
def add(row,lo=-np.inf,hi=np.inf):
    rows.append({int(j):float(v) for j,v in row.items() if v!=0})
    clo.append(float(lo));chi.append(float(hi))
def merge(row,j,c):
    row[j]=row.get(j,0.)+c
prebounds=[]
binary=[]
for ell,L in enumerate(Ls):
    this=[]
    for k,e0 in enumerate(L["es"]):
        e=np.array(e0,dtype=float)
        own=start[ell]+k
        a=e[1:]*sc[:len(e)-1]/sc[own]
        b=e[0]/sc[own]
        if ell==0: lo,hi=lb1[k],ub1[k]
        elif ell==1: lo,hi=l2[k]/64.,u2[k]/64.
        else:
            al=np.array(vlow[:len(a)]); au=np.array(vhigh[:len(a)])
            lo=b+np.where(a>=0,a*al,a*au).sum()
            hi=b+np.where(a>=0,a*au,a*al).sum()
            lo-=1e-8;hi+=1e-8
        this.append((lo,hi))
        vlow.append(max(0.,lo));vhigh.append(max(0.,hi))
        ar={j:float(c) for j,c in enumerate(a) if c}
        if hi<=0:
            add(ar,hi=-b)
        elif lo>=0:
            row={j:-c for j,c in ar.items()};row[own]=1.
            add(row,lo=b,hi=b)
        else:
            # g >= affine preactivation
            row={j:-c for j,c in ar.items()};row[own]=1.
            add(row,lo=b)
            binary.append((own,ar,b,lo,hi))
    prebounds.append(this)
base_nv=nv
integrality=[0]*base_nv
for own,ar,b,lo,hi in binary:
    d=nv;nv+=1
    vlow.append(0.);vhigh.append(1.);integrality.append(1)
    row={j:-c for j,c in ar.items()};row[own]=1.;row[d]=-lo
    add(row,hi=b-lo)
    add({own:1.,d:-hi},hi=0.)
print("MILP base variables",base_nv,"binary variables",len(binary))
# Monotone/Lipschitz bounds for paired second-layer ReLUs.
deltas={}
for ka,kb,r,diff,c in T["pairs"]:
    assert r==1
    dv={t-1:float(v) for t,v in diff}
    deltas[ka]=dv
    ia=start[1]+ka;ib=start[1]+kb
    add({ia:1.,ib:-1.},lo=0.)
    row={ia:1.,ib:-1.}
    for j,c in dv.items(): merge(row,j,-c*sc[j]/64.)
    add(row,hi=0.)
# Both third-layer expressions have identical coefficients after paired relabeling.
for ka,kb,r,diff,c in T3["pairs3"]:
    assert r==1 and not diff
    ia=start[2]+ka;ib=start[2]+kb
    e=Ls[2]["es"][ka]
    width=17+ns[0]
    D={}
    for k,dv in deltas.items():
        coef=abs(float(e[width+k]))
        for j,v in dv.items(): merge(D,j,coef*v*sc[j]/4096.)
    row={ia:1.,ib:-1.}
    for j,v in D.items(): merge(row,j,-v)
    add(row,hi=0.)
    row={ia:-1.,ib:1.}
    for j,v in D.items(): merge(row,j,-v)
    add(row,hi=0.)
rr=[];cc=[];vv=[]
for i,row in enumerate(rows):
    for j,v in row.items():
        rr.append(i);cc.append(j);vv.append(v)
M=csr_matrix((vv,(rr,cc)),shape=(len(rows),nv))
obj=np.zeros(nv)
obj[:base_nv]=np.array(S["res"][1:],dtype=float)/S["resden"]*sc
model=dict(M=M,lo=np.array(clo),hi=np.array(chi),vl=np.array(vlow),vu=np.array(vhigh),
           integrality=np.array(integrality),obj=obj,base_nv=base_nv,start=start,ns=ns,
           prebounds=prebounds,l2=l2,u2=u2,sc=sc)
pickle.dump(model,open("/work/milp_model.pkl","wb"))
print("constraints",M.shape,"nonzeros",M.nnz,"objective nonzeros",np.count_nonzero(obj),flush=True)
r=milp(-obj,integrality=model["integrality"],bounds=Bounds(model["vl"],model["vu"]),
       constraints=LinearConstraint(M,model["lo"],model["hi"]),
       options={"time_limit":180.,"mip_rel_gap":0.01})
print("MILP status",r.status,r.message)
for k in ("fun","mip_gap","mip_node_count","mip_dual_bound"):
    print(k,getattr(r,k,None))
if r.x is not None:
    x=np.clip(r.x[:16],-1,1)
    np.save("/work/milp_candidate.npy",x[None,:])
    print("Saved solver witness:",x)
