# WHY: Build a saliency-protected merge using only source weight changes, weight geometry, and weight products.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist

old=np.load("/work/merge_diagnostics.npz")
sig=old["sig"]; scale=old["scale"]
K=np.concatenate([W["A_conv6_w"].reshape(128,-1),W["B_conv6_w"].reshape(128,-1)])
b6=np.r_[W["A_conv6_b"],W["B_conv6_b"]]
V=np.c_[K,b6]/scale[:,None]
F0=np.zeros((256,256))
F0[:128,:128]=W["A_fc1_w"];F0[128:,128:]=W["B_fc1_w"]
F=F0*scale[None,:]
b1=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
O=np.zeros((16,256))
for j,p in enumerate(["A","B"]):
    a=W[p+"_fc2_w"]
    O[j*8:j*8+8,j*128:j*128+128]=a-a.mean(0,keepdims=True)
bo=np.r_[W["A_fc2_b"]-W["A_fc2_b"].mean(),W["B_fc2_b"]-W["B_fc2_b"].mean()]

def make_groups(signature,saliency,nkeep=48):
    fixed=np.r_[np.argsort(-saliency[:128],kind="stable")[:nkeep],
                128+np.argsort(-saliency[128:],kind="stable")[:nkeep]]
    fixed=np.sort(fixed)
    remaining=np.setdiff1d(np.arange(256),fixed)
    tree=linkage(pdist(signature[remaining],metric="cosine"),method="average")
    labrem=fcluster(tree,128-len(fixed),criterion="maxclust")-1
    labels=np.empty(256,dtype=int)
    labels[fixed]=np.arange(len(fixed))
    labels[remaining]=len(fixed)+labrem
    P=np.zeros((256,128));P[np.arange(256),labels]=1
    return P,labels,fixed

def merge_affine(V,O,P):
    # With o=sum_i o_i, preserve the explicit affine weight product sum_i o_i v_i.
    # A nonnegative centroid prevents extrapolation outside a cluster's kernel hull.
    M=np.zeros((128,256))
    score_old=score_new=0.
    for c in range(128):
        ind=np.flatnonzero(P[:,c])
        if len(ind)==1:
            M[c,ind]=1
            continue
        oc=O[:,ind]; vi=V[ind]
        out=oc.sum(1)
        dots=out@oc
        reg=max(np.mean(np.sum(oc*oc,axis=0)), -dots.min()+1e-12)
        alpha=(dots+reg)/(np.dot(out,out)+len(ind)*reg)
        baseline=np.linalg.norm(oc,axis=0)
        baseline/=baseline.sum()
        target=oc@vi
        def error(a):
            return np.linalg.norm(target-out[:,None]*(a@vi)[None,:])**2
        ea,eb=error(alpha),error(baseline)
        # Selection is strictly by a product of supplied weight tensors.
        if eb<ea: alpha=baseline
        M[c,ind]=alpha
        score_old+=eb;score_new+=min(ea,eb)
    return M@V,O@P,M,(score_old,score_new)

sal6=np.r_[np.linalg.norm(W["A_fc1_w"]-W["base_fc1_w"],axis=0),
           np.linalg.norm(W["B_fc1_w"]-W["base_fc1_w"],axis=0)]
P,lab,fixed=make_groups(sig,sal6)
Vm,Fm,M,e6=merge_affine(V,F,P)

direct=Fm.copy()
path=Fm@(M@sig)
direct/=np.sqrt(np.mean(np.sum(direct*direct,axis=1)))
path/=np.sqrt(np.mean(np.sum(path*path,axis=1)))
sig1=np.c_[direct/np.sqrt(2),path/np.sqrt(2),b1]
scale1=np.linalg.norm(sig1,axis=1)
U=np.c_[Fm,b1]/scale1[:,None]
sig1/=scale1[:,None]
On=O*scale1[None,:]
sal1=np.r_[np.linalg.norm(W["A_fc1_w"]-W["base_fc1_w"],axis=1),
           np.linalg.norm(W["B_fc1_w"]-W["base_fc1_w"],axis=1)]*np.linalg.norm(O,axis=0)
P1,lab1,fixed1=make_groups(sig1,sal1)
Um,Om,M1,e1=merge_affine(U,On,P1)

ans={k[5:]:np.array(W[k],dtype=np.float64,copy=True) for k in W if k.startswith("base_")}
ans["conv6_w"]=Vm[:,:-1].reshape(128,128,7,1)
ans["conv6_b"]=Vm[:,-1]
ans["fc1_w"]=Um[:,:-1];ans["fc1_b"]=Um[:,-1]
ans["fc2_w"]=Om;ans["fc2_b"]=bo
np.savez("/work/protected_merge.npz",**ans)
np.savez("/work/protected_diagnostics.npz",P=P,M=M,P1=P1,M1=M1,lab=lab,lab1=lab1,
         fixed=fixed,fixed1=fixed1,scale=scale,scale1=scale1,sal6=sal6,sal1=sal1,sig=sig,sig1=sig1)
for name,l,keep in [("conv6",lab,fixed),("fc1",lab1,fixed1)]:
    print(name,"protected A",keep[keep<128],"B",keep[keep>=128]-128)
    sizes=np.bincount(l)
    print("groups",len(sizes),"largest",np.sort(sizes)[-10:])
print("affine weight-product errors, baseline -> output-aware",e6,e1)
