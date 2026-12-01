# WHY: Build a fixed weight-only, path-aware agglomerative merge; no EXECUTE data enters this construction.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

# Weight-only signatures include both spatial kernels and their pooled linear compositions.
k5=W["base_conv5_w"][:,:,0,:]
k6=np.concatenate([W["A_conv6_w"][:,:,:,0],W["B_conv6_w"][:,:,:,0]],axis=0)
b6=np.r_[W["A_conv6_b"],W["B_conv6_b"]]
base6=W["base_conv6_w"][:,:,:,0]
bbase=W["base_conv6_b"]
valid=np.array([[0<=u-t+3<8 for t in range(7)] for u in range(8)],dtype=float)
def signatures(k):
    full=np.einsum("oiy,ixz->oxyz",k,k5,optimize=True).reshape(k.shape[0],-1)
    y=np.einsum("oiy,uy->oiu",k,valid)
    x=np.einsum("icx,vx->icv",k5,valid)
    pooled=np.einsum("oiu,icv->ocuv",y,x,optimize=True).reshape(k.shape[0],-1)/64
    return full,pooled
full,pool=signatures(k6)
full0,pool0=signatures(base6)
def remove_bias_coupling(a,a0):
    bc=bbase-bbase.mean()
    direction=bc@a0/np.dot(bc,bc)
    return a-(b6-bbase.mean())[:,None]*direction
full=remove_bias_coupling(full,full0)
pool=remove_bias_coupling(pool,pool0)
# Equal total contributions for full-kernel and pooled-kernel geometry.
full/=np.sqrt(np.mean(np.sum(full*full,axis=1)))
pool/=np.sqrt(np.mean(np.sum(pool*pool,axis=1)))
sig=np.concatenate([full,pool],axis=1)/np.sqrt(2)
# Positive row rescaling is an exact ReLU symmetry before compression.
scale=np.linalg.norm(sig,axis=1)
v=np.c_[k6.reshape(256,-1),b6]/scale[:,None]
sig=sig/scale[:,None]
F=np.zeros((256,256),dtype=np.float64)
F[:128,:128]=W["A_fc1_w"];F[128:,128:]=W["B_fc1_w"]
F*=scale[None,:]
b1=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
O=np.zeros((16,256),dtype=np.float64)
for j,p in enumerate(["A","B"]):
    o=W[p+"_fc2_w"]
    O[j*8:j*8+8,j*128:j*128+128]=o-o.mean(axis=0,keepdims=True)
bo=np.r_[W["A_fc2_b"]-W["A_fc2_b"].mean(),W["B_fc2_b"]-W["B_fc2_b"].mean()]

# Agglomeration uses only weight distances. Average linkage recognizes repeated directions.
tree=linkage(pdist(sig,metric="cosine"),method="average")
lab=fcluster(tree,128,criterion="maxclust")-1
P=np.zeros((256,128))
P[np.arange(256),lab]=1
importance=np.linalg.norm(F,axis=0)
M=(P.T*importance[None,:])/np.maximum(P.T@importance,1e-30)[:,None]
vm=M@v
Fm=F@P
# fc1 signatures: affine incoming weights, and linear contractions through retained kernels.
km=vm[:,:-1]
sm=M@sig
direct=Fm.copy()
path=Fm@sm
direct/=np.sqrt(np.mean(np.sum(direct*direct,axis=1)))
path/=np.sqrt(np.mean(np.sum(path*path,axis=1)))
sig1=np.c_[direct/np.sqrt(2),path/np.sqrt(2),b1]
scale1=np.linalg.norm(sig1,axis=1)
u=np.c_[Fm,b1]/scale1[:,None]
sig1/=scale1[:,None]
On=O*scale1[None,:]
tree1=linkage(pdist(sig1,metric="cosine"),method="average")
lab1=fcluster(tree1,128,criterion="maxclust")-1
P1=np.zeros((256,128));P1[np.arange(256),lab1]=1
importance1=np.linalg.norm(On,axis=0)
M1=(P1.T*importance1[None,:])/np.maximum(P1.T@importance1,1e-30)[:,None]
um=M1@u
Om=On@P1

ans={k[5:]:np.array(W[k],dtype=np.float64,copy=True) for k in W if k.startswith("base_")}
ans["conv6_w"]=vm[:,:-1].reshape(128,128,7,1)
ans["conv6_b"]=vm[:,-1]
ans["fc1_w"]=um[:,:-1]; ans["fc1_b"]=um[:,-1]
ans["fc2_w"]=Om; ans["fc2_b"]=bo
np.savez("/work/weight_merge.npz",**ans)
np.savez("/work/merge_diagnostics.npz",P=P,M=M,P1=P1,M1=M1,lab=lab,lab1=lab1,
         scale=scale,scale1=scale1,sig=sig,sig1=sig1)
for name,l in [("conv6",lab),("fc1",lab1)]:
    sizes=np.bincount(l)
    print(name,"groups",len(sizes),"singletons",np.sum(sizes==1),"largest",np.sort(sizes)[-12:])
print("candidate saved /work/weight_merge.npz")
