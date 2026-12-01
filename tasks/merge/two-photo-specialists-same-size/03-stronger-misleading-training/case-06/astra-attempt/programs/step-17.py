# WHY: Construct the final network by protected neuron copying, convex weight-space fusion, and outgoing-weight redistribution.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist

geo=np.load("/work/merge_diagnostics.npz")
S=geo["sig"]*geo["scale"][:,None]
K=np.concatenate([W["A_conv6_w"].reshape(128,-1),W["B_conv6_w"].reshape(128,-1)])
V=np.c_[K,np.r_[W["A_conv6_b"],W["B_conv6_b"]]]
F=np.zeros((256,256));F[:128,:128]=W["A_fc1_w"];F[128:,128:]=W["B_fc1_w"]
b1=np.r_[W["A_fc1_b"],W["B_fc1_b"]]
O=np.zeros((16,256))
for j,p in enumerate(["A","B"]):
    o=W[p+"_fc2_w"]
    O[j*8:j*8+8,j*128:j*128+128]=o-o.mean(0,keepdims=True)
bo=np.r_[W["A_fc2_b"]-W["A_fc2_b"].mean(),W["B_fc2_b"]-W["B_fc2_b"].mean()]

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)

def groups(signature,saliency):
    fixed=np.sort(np.r_[np.argsort(-saliency[:128],kind="stable")[:48],
                       128+np.argsort(-saliency[128:],kind="stable")[:48]])
    rem=np.setdiff1d(np.arange(256),fixed)
    tree=linkage(pdist(unit(signature)[rem],metric="cosine"),method="average")
    lab=np.empty(256,dtype=int)
    lab[fixed]=np.arange(96)
    lab[rem]=96+fcluster(tree,32,criterion="maxclust")-1
    P=np.zeros((256,128));P[np.arange(256),lab]=1.
    return P,lab,fixed

def centroids(v,o,P):
    M=np.zeros((128,256))
    for c in range(128):
        ids=np.flatnonzero(P[:,c])
        if len(ids)==1:
            M[c,ids]=1.
            continue
        oc=o[:,ids]; out=oc.sum(1); dots=out@oc
        reg=max(float(np.mean(np.sum(oc*oc,axis=0))),float(-dots.min()+1e-12))
        a=(dots+reg)/(out@out+len(ids)*reg)
        uniform=np.ones(len(ids))/len(ids)
        target=oc@v[ids]
        # Only an explicit weight-product error is compared.
        err=lambda q: np.linalg.norm(target-out[:,None]*(q@v[ids])[None,:])**2
        if err(uniform)<err(a): a=uniform
        M[c,ids]=a
    return M@v,M

def simplex(x):
    s=np.sort(x)[::-1]
    css=np.cumsum(s)-1.
    active=np.flatnonzero(s-css/np.arange(1,len(s)+1)>0)
    theta=css[active[-1]]/(active[-1]+1)
    return np.maximum(x-theta,0.)

def convex_map(v,prototypes,signature,proto_signature,P,fixed):
    R=P.copy()
    sim=unit(signature)@unit(proto_signature).T
    fixedset=set(fixed.tolist())
    changed=0
    old_error=new_error=0.
    for i in range(len(v)):
        if i in fixedset:continue
        own=int(P[i].argmax())
        js=np.unique(np.r_[np.flatnonzero(sim[i]>=.90),own])
        if len(js)==1:continue
        a0=P[i,js].copy()
        p=prototypes[js]
        lam=.05*float(v[i]@v[i])
        G=p@p.T+lam*np.eye(len(js))
        c=p@v[i]+lam*a0
        step=1./max(np.linalg.eigvalsh(G)[-1],1e-30)
        a=a0.copy()
        for _ in range(150):
            nxt=simplex(a-step*(G@a-c))
            if np.max(np.abs(nxt-a))<1e-10:
                a=nxt;break
            a=nxt
        initial=np.linalg.norm(a0@p-v[i])**2
        final=np.linalg.norm(a@p-v[i])**2
        if final<=initial+1e-12:
            R[i]=0.;R[i,js]=a
            changed+=int(np.linalg.norm(a-a0)>1e-5)
            old_error+=initial;new_error+=final
    return R,(changed,old_error,new_error)

sal6=np.r_[np.linalg.norm(W["A_fc1_w"]-W["base_fc1_w"],axis=0),
           np.linalg.norm(W["B_fc1_w"]-W["base_fc1_w"],axis=0)]
P,lab,fix=groups(S,sal6)
Vm,M=centroids(V,F,P)
Sm=M@S
R,e6=convex_map(V,Vm,S,Sm,P,fix)
Fm=F@R

direct=Fm/np.sqrt(np.mean(np.sum(Fm*Fm,axis=1)))
path=Fm@Sm
path/=np.sqrt(np.mean(np.sum(path*path,axis=1)))
S1=np.c_[direct/np.sqrt(2),path/np.sqrt(2),b1]
U=np.c_[Fm,b1]
sal1=np.r_[np.linalg.norm(W["A_fc1_w"]-W["base_fc1_w"],axis=1),
           np.linalg.norm(W["B_fc1_w"]-W["base_fc1_w"],axis=1)]*np.linalg.norm(O,axis=0)
P1,lab1,fix1=groups(S1,sal1)
Um,M1=centroids(U,O,P1)
R1,e1=convex_map(U,Um,S1,M1@S1,P1,fix1)
Om=O@R1

ans={k[5:]:np.array(W[k],dtype=np.float64,copy=True) for k in W if k.startswith("base_")}
ans["conv6_w"]=Vm[:,:-1].reshape(128,128,7,1)
ans["conv6_b"]=Vm[:,-1]
ans["fc1_w"]=Um[:,:-1];ans["fc1_b"]=Um[:,-1]
ans["fc2_w"]=Om;ans["fc2_b"]=bo
for k,a in ans.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_design.npz",P=P,R=R,M=M,P1=P1,R1=R1,M1=M1,
         labels6=lab,labels1=lab1,protected6=fix,protected1=fix1)
print("conv6 convex redistribution: changed rows, old/new weight error",e6)
print("fc1 convex redistribution: changed rows, old/new weight error",e1)
print("largest conv6/fc1 cluster sizes",np.sort(P.sum(0))[-8:],np.sort(P1.sum(0))[-8:])
print("saved /work/answer.npz; largest entry",max(np.abs(a).max() for a in ans.values()))
