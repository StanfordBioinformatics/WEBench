# WHY: Optimize a weight-only bounded-distortion merge, using no images, activations, or outputs.
import numpy as np, json
from scipy.optimize import lsq_linear, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
np.set_printoptions(precision=5,suppress=True,linewidth=160)
R=3.0
coverage=1-np.abs(np.arange(7)-3)/8
bw=W["base_conv6_w"][:,:,:,0]
C0=np.einsum("oik,k->oi",bw,coverage)
coef=np.linalg.lstsq(np.c_[C0.sum(1),np.ones(128)],W["base_conv6_b"],rcond=None)[0]
mu0=-coef[0]
mu=lsq_linear(np.vstack([C0,np.eye(128)]),
              np.r_[-W["base_conv6_b"]+coef[1],np.full(128,mu0)],
              bounds=(0,np.inf),tol=1e-10).x
data={}
for p in ["A","B"]:
    ww=np.array(W[p+"_conv6_w"][:,:,:,0])
    bb=np.array(W[p+"_conv6_b"])
    h=np.sort(np.argsort(np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1))[-64:])
    head=W[p+"_fc2_w"][:,h]
    head=head-head.mean(0,keepdims=True)
    lip=np.linalg.norm(head,2)
    col=np.linalg.norm(W[p+"_fc1_w"][h,:],axis=0)*lip
    n=np.linalg.norm(ww.reshape(128,-1),axis=1)
    means=[]; scales=[]
    for r in range(8):
        k=np.flatnonzero((r+np.arange(7)-3>=0)&(r+np.arange(7)-3<8))
        means.append(np.einsum("oik,i->o",ww[:,:,k],mu)+bb)
        scales.append(np.linalg.norm(ww[:,:,k].reshape(128,-1),axis=1))
    means=np.array(means);scales=np.array(scales)
    drop=col*np.maximum(means+R*scales,0).mean(0)
    protected=np.flatnonzero((ww-bw).sum((1,2))>10)
    data[p]=dict(w=ww,b=bb,h=h,lip=lip,col=col,n=n,means=means,drop=drop,protected=protected)
    print(p,"head Lipschitz",lip,"protected",protected)
a=data["A"];b=data["B"]
ua=a["w"]/a["n"][:,None,None]
ub=b["w"]/b["n"][:,None,None]
dist=np.zeros(128)
for r in range(8):
    k=np.flatnonzero((r+np.arange(7)-3>=0)&(r+np.arange(7)-3<8))
    dw=ua[:,:,k]-ub[:,:,k]
    dist+=(R*np.linalg.norm(dw.reshape(128,-1),axis=1)+
           np.abs(a["means"][r]/a["n"]-b["means"][r]/b["n"]))/8
pa=a["col"]*a["n"];pb=b["col"]*b["n"]
lam=pa/(pa+pb)
pair=pa*pb/(pa+pb)*dist
# Variables: drop_A[128], drop_B[128], merge_same_index[128], maximum_bound.
nvar=385
M=lil_matrix((259,nvar))
lo=np.full(259,-np.inf);hi=np.full(259,np.inf)
for j in range(128):
    M[j,j]=1;M[j,256+j]=1;hi[j]=1
    M[128+j,128+j]=1;M[128+j,256+j]=1;hi[128+j]=1
M[256,:384]=1;lo[256]=hi[256]=128
M[257,:128]=a["drop"];M[257,256:384]=pair;M[257,384]=-1;hi[257]=0
M[258,128:256]=b["drop"];M[258,256:384]=pair;M[258,384]=-1;hi[258]=0
lower=np.zeros(nvar);upper=np.r_[np.ones(384),np.inf]
upper[a["protected"]]=0
upper[128+b["protected"]]=0
cost=np.zeros(nvar);cost[-1]=1
result=milp(cost,integrality=np.r_[np.ones(384),0],
            bounds=Bounds(lower,upper),constraints=LinearConstraint(M.tocsr(),lo,hi),
            options={"time_limit":120.0,"mip_rel_gap":1e-8})
print("Solver",result.message,"objective",result.fun,"gap",getattr(result,"mip_gap",None))
assert result.x is not None
sol=np.rint(result.x[:384]).astype(int)
da,db,merge=sol[:128],sol[128:256],sol[256:]
assert int(sol.sum())==128
assert np.all(da+merge<=1) and np.all(db+merge<=1)
print("pruned A/B",int(da.sum()),int(db.sum()),"shared",int(merge.sum()))
print("A retained",np.flatnonzero(da==0))
print("B retained",np.flatnonzero(db==0))
print("shared indices",np.flatnonzero(merge))
print("bound A",np.dot(da,a["drop"])+np.dot(merge,pair),
      "bound B",np.dot(db,b["drop"])+np.dot(merge,pair))
net={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
net["conv6_w"]=np.zeros((128,128,7,1))
net["conv6_b"]=np.zeros(128)
net["attn_q"]=np.zeros(128)
net["fc1_w"]=np.zeros((128,128))
net["fc1_b"]=np.r_[W["A_fc1_b"][a["h"]],W["B_fc1_b"][b["h"]]].astype(np.float64)
net["fc2_w"]=np.zeros((16,128))
net["fc2_w"][:8,:64]=W["A_fc2_w"][:,a["h"]]
net["fc2_w"][8:,64:]=W["B_fc2_w"][:,b["h"]]
net["fc2_b"]=np.r_[W["A_fc2_b"],W["B_fc2_b"]].astype(np.float64)
mapping=[]
slot=0
for j in range(128):
    if merge[j]:
        alpha=lam[j]
        net["conv6_w"][slot,:,:,0]=alpha*ua[j]+(1-alpha)*ub[j]
        net["conv6_b"][slot]=alpha*a["b"][j]/a["n"][j]+(1-alpha)*b["b"][j]/b["n"][j]
        net["fc1_w"][:64,slot]=W["A_fc1_w"][a["h"],j]*a["n"][j]
        net["fc1_w"][64:,slot]=W["B_fc1_w"][b["h"],j]*b["n"][j]
        mapping.append(["shared",int(j),float(alpha)])
        slot+=1
    else:
        for gi,(p,d,pruned) in enumerate([("A",a,da),("B",b,db)]):
            if not pruned[j]:
                net["conv6_w"][slot,:,:,0]=d["w"][j]
                net["conv6_b"][slot]=d["b"][j]
                net["fc1_w"][gi*64:(gi+1)*64,slot]=W[p+"_fc1_w"][d["h"],j]
                mapping.append([p,int(j)])
                slot+=1
assert slot==128
np.savez("/work/bound_packed.npz",**net)
np.savez("/work/answer.npz",**net)
meta={"radius":R,"objective":float(result.fun),"mapping":mapping,
      "A_fc1":a["h"].tolist(),"B_fc1":b["h"].tolist(),
      "A_pruned":np.flatnonzero(da).tolist(),"B_pruned":np.flatnonzero(db).tolist(),
      "shared":np.flatnonzero(merge).tolist()}
json.dump(meta,open("/work/bound_packed.json","w"))
np.savez("/work/bound_costs.npz",A_drop=a["drop"],B_drop=b["drop"],pair=pair,
         A_pruned=da,B_pruned=db,merged=merge,mu=mu)
print("Saved minimax weight-bound design to answer.npz")
