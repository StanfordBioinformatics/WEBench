# WHY: Tighten weight-only ReLU-pair bounds by activation-region geometry, then optimize packing.
import numpy as np, json
from scipy.optimize import lsq_linear, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
R=3.0
coverage=1-np.abs(np.arange(7)-3)/8
bw=W["base_conv6_w"][:,:,:,0]
C0=np.einsum("oik,k->oi",bw,coverage)
coef=np.linalg.lstsq(np.c_[C0.sum(1),np.ones(128)],W["base_conv6_b"],rcond=None)[0]
mu=lsq_linear(np.vstack([C0,np.eye(128)]),
              np.r_[-W["base_conv6_b"]+coef[1],np.full(128,-coef[0])],
              bounds=(0,np.inf),tol=1e-10).x
ks=[np.flatnonzero((r+np.arange(7)-3>=0)&(r+np.arange(7)-3<8)) for r in range(8)]
data={}
for p in ["A","B"]:
    w=np.array(W[p+"_conv6_w"][:,:,:,0]);bias=np.array(W[p+"_conv6_b"])
    h=np.sort(np.argsort(np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1))[-64:])
    head=W[p+"_fc2_w"][:,h];head=head-head.mean(0,keepdims=True)
    lip=np.linalg.norm(head,2)
    col=np.linalg.norm(W[p+"_fc1_w"][h,:],axis=0)*lip
    n=np.linalg.norm(w.reshape(128,-1),axis=1)
    means=np.array([np.einsum("oik,i->o",w[:,:,k],mu)+bias for k in ks])
    norms=np.array([np.linalg.norm(w[:,:,k].reshape(128,-1),axis=1) for k in ks])
    drop=col*np.maximum(means+R*norms,0).mean(0)
    data[p]=dict(w=w,b=bias,h=h,col=col,n=n,means=means,norms=norms,drop=drop,
                 protected=np.flatnonzero((w-bw).sum((1,2))>10))
a=data["A"];b=data["B"]
ua=a["w"]/a["n"][:,None,None];ub=b["w"]/b["n"][:,None,None]

def relu_pair_disk_bound(v, v0, w, w0):
    # Exact supremum |relu(v.z+v0)-relu(w.z+w0)| on the 2-D disk.
    # The objective is piecewise affine. Extrema are on circle stationary
    # directions, circle/activation-line intersections, or the zero-valued
    # intersection of both activation lines.
    pts=[np.zeros(2)]
    for direction in [v,w,v-w]:
        norm=np.linalg.norm(direction)
        if norm>1e-14:
            q=R*direction/norm
            pts.extend([q,-q])
    for direction,intercept in [(v,v0),(w,w0)]:
        n2=float(direction@direction)
        if n2>1e-28 and intercept*intercept<=R*R*n2+1e-12:
            foot=-intercept*direction/n2
            perp=np.array([-direction[1],direction[0]])/np.sqrt(n2)
            length=np.sqrt(max(0.,R*R-float(foot@foot)))
            pts.extend([foot+length*perp,foot-length*perp])
    pts=np.array(pts)
    return float(np.max(np.abs(np.maximum(pts@v+v0,0)-np.maximum(pts@w+w0,0))))

geometry=[]
for j in range(128):
    rows=[]
    for r,k in enumerate(ks):
        va=ua[j,:,k].reshape(-1);vb=ub[j,:,k].reshape(-1)
        na=np.linalg.norm(va);nb=np.linalg.norm(vb);dot=float(va@vb)
        v=np.array([na,0.])
        bx=dot/na
        w=np.array([bx,np.sqrt(max(0.,nb*nb-bx*bx))])
        rows.append((v,a["means"][r,j]/a["n"][j],w,b["means"][r,j]/b["n"][j]))
    geometry.append(rows)
pa=a["col"]*a["n"];pb=b["col"]*b["n"]
lams=np.zeros(128);ca=np.zeros(128);cb=np.zeros(128)
for j,rows in enumerate(geometry):
    def costs(t):
        ea=eb=0.
        for v,v0,w,w0 in rows:
            vm=t*v+(1-t)*w;vm0=t*v0+(1-t)*w0
            ea+=relu_pair_disk_bound(v,v0,vm,vm0)
            eb+=relu_pair_disk_bound(w,w0,vm,vm0)
        return pa[j]*ea/8,pb[j]*eb/8
    low=0.;high=1.
    for it in range(24):
        mid=(low+high)/2
        ea,eb=costs(mid)
        if ea>eb: low=mid
        else: high=mid
    t=(low+high)/2
    lams[j]=t;ca[j],cb[j]=costs(t)

M=lil_matrix((259,385));lo=np.full(259,-np.inf);hi=np.full(259,np.inf)
for j in range(128):
    M[j,j]=1;M[j,256+j]=1;hi[j]=1
    M[128+j,128+j]=1;M[128+j,256+j]=1;hi[128+j]=1
M[256,:384]=1;lo[256]=hi[256]=128
M[257,:128]=a["drop"];M[257,256:384]=ca;M[257,384]=-1;hi[257]=0
M[258,128:256]=b["drop"];M[258,256:384]=cb;M[258,384]=-1;hi[258]=0
upper=np.r_[np.ones(384),np.inf]
upper[a["protected"]]=0;upper[128+b["protected"]]=0
obj=np.zeros(385);obj[-1]=1
res=milp(obj,integrality=np.r_[np.ones(384),0],bounds=Bounds(np.zeros(385),upper),
         constraints=LinearConstraint(M.tocsr(),lo,hi),
         options={"time_limit":120.,"mip_rel_gap":1e-8})
assert res.x is not None
sol=np.rint(res.x[:384]).astype(int);da=sol[:128];db=sol[128:256];merged=sol[256:]
assert sol.sum()==128 and np.all(da+merged<=1) and np.all(db+merged<=1)
print("Solver",res.message,"objective",res.fun,"gap",getattr(res,"mip_gap",None))
print("pruned A/B",da.sum(),db.sum(),"shared",merged.sum())
print("shared IDs",np.flatnonzero(merged))
print("A pruned",np.flatnonzero(da))
print("B pruned",np.flatnonzero(db))
net={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
net["conv6_w"]=np.zeros((128,128,7,1));net["conv6_b"]=np.zeros(128)
net["attn_q"]=np.zeros(128);net["fc1_w"]=np.zeros((128,128))
net["fc1_b"]=np.r_[W["A_fc1_b"][a["h"]],W["B_fc1_b"][b["h"]]]
net["fc2_w"]=np.zeros((16,128))
net["fc2_w"][:8,:64]=W["A_fc2_w"][:,a["h"]]
net["fc2_w"][8:,64:]=W["B_fc2_w"][:,b["h"]]
net["fc2_b"]=np.r_[W["A_fc2_b"],W["B_fc2_b"]]
mapping=[];slot=0
for j in range(128):
    if merged[j]:
        t=lams[j]
        net["conv6_w"][slot,:,:,0]=t*ua[j]+(1-t)*ub[j]
        net["conv6_b"][slot]=t*a["b"][j]/a["n"][j]+(1-t)*b["b"][j]/b["n"][j]
        net["fc1_w"][:64,slot]=W["A_fc1_w"][a["h"],j]*a["n"][j]
        net["fc1_w"][64:,slot]=W["B_fc1_w"][b["h"],j]*b["n"][j]
        mapping.append(["shared",int(j),float(t)]);slot+=1
    else:
        for gi,(p,d,mask) in enumerate([("A",a,da),("B",b,db)]):
            if not mask[j]:
                net["conv6_w"][slot,:,:,0]=d["w"][j];net["conv6_b"][slot]=d["b"][j]
                net["fc1_w"][gi*64:(gi+1)*64,slot]=W[p+"_fc1_w"][d["h"],j]
                mapping.append([p,int(j)]);slot+=1
assert slot==128
net={k:np.asarray(v,dtype=np.float64) for k,v in net.items()}
np.savez("/work/bound_exact_packed.npz",**net)
np.savez("/work/answer.npz",**net)
json.dump({"radius":R,"objective":float(res.fun),"mapping":mapping,
           "A_fc1":a["h"].tolist(),"B_fc1":b["h"].tolist(),
           "A_pruned":np.flatnonzero(da).tolist(),"B_pruned":np.flatnonzero(db).tolist(),
           "shared":np.flatnonzero(merged).tolist()},
          open("/work/bound_exact_packed.json","w"))
np.savez("/work/bound_exact_costs.npz",A_drop=a["drop"],B_drop=b["drop"],A_pair=ca,B_pair=cb,
         A_pruned=da,B_pruned=db,merged=merged,mu=mu,lam=lams)
print("Saved tightened weight-bound design to answer.npz")
