# WHY: Construct a fixed-width merge using only weight geometry and analytic affine-head folding.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.cluster.vq import kmeans2

ans={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
meta={}
for gi,p in enumerate(["A","B"]):
    D6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    D1=W[p+"_fc1_w"]-W["base_fc1_w"]
    mu6=np.median(D6,axis=0); mu6/=np.linalg.norm(mu6)
    cosine=D6@mu6/np.linalg.norm(D6,axis=1)
    residual6=np.linalg.norm(D6-(D6@mu6)[:,None]*mu6,axis=1)
    outgoing=np.linalg.norm(D1,axis=0)
    feat=np.stack([cosine,np.log(residual6),np.log(outgoing)],axis=1)
    feat=(feat-feat.mean(0))/feat.std(0)
    best=None
    for seed in range(20):
        centers,lab=kmeans2(feat,2,iter=100,minit="++",seed=seed)
        loss=np.sum((feat-centers[lab])**2)
        if best is None or loss<best[0]: best=(loss,centers,lab)
    _,centers,lab=best
    suppressed=np.argmax(centers[:,0])
    active=1-suppressed
    priority=np.sum((feat-centers[suppressed])**2,axis=1)-np.sum((feat-centers[active])**2,axis=1)
    keep6=np.sort(np.argsort(priority)[-64:])

    labs=fcluster(linkage(D1,method="ward"),9,criterion="maxclust")
    clusters=[np.where(labs==j)[0] for j in np.unique(labs)]
    compact=max(clusters,key=len)
    mu1=D1[compact].mean(0)
    u1=mu1/np.linalg.norm(mu1)
    residual1=D1-(D1@u1)[:,None]*u1
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    cb=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    priority1=np.linalg.norm(residual1,axis=1)*np.linalg.norm(C,axis=0)
    nonlinear=np.sort(np.argsort(priority1)[-56:])
    other=np.setdiff1d(np.arange(128),nonlinear)
    mb=np.mean(W[p+"_fc1_b"][compact]-W["base_fc1_b"][compact])
    positive_direction=np.maximum(mu1,0)/max(abs(mb),1e-8)
    sign_proxy=W[p+"_fc1_w"]@positive_direction+W[p+"_fc1_b"]
    linear=other[sign_proxy[other]>0]
    dropped=other[sign_proxy[other]<=0]

    cidx=np.arange(gi*64,(gi+1)*64)
    hidx=np.arange(gi*64,gi*64+56)
    aidx=np.arange(gi*64+56,(gi+1)*64)
    rows=np.arange(gi*8,(gi+1)*8)
    ans["conv6_w"][cidx]=W[p+"_conv6_w"][keep6]
    ans["conv6_b"][cidx]=W[p+"_conv6_b"][keep6]
    ans["fc1_w"][np.ix_(hidx,cidx)]=W[p+"_fc1_w"][np.ix_(nonlinear,keep6)]
    ans["fc1_b"][hidx]=W[p+"_fc1_b"][nonlinear]
    ans["fc2_w"][np.ix_(rows,hidx)]=C[:,nonlinear]
    L=C[:,linear]@W[p+"_fc1_w"][np.ix_(linear,keep6)]
    lb=C[:,linear]@W[p+"_fc1_b"][linear]+cb
    positive_L=L-L.min(axis=0,keepdims=True)
    positive_b=lb-lb.min()
    ans["fc1_w"][np.ix_(aidx,cidx)]=positive_L
    ans["fc1_b"][aidx]=positive_b
    ans["fc2_w"][np.ix_(rows,aidx)]=np.eye(8)
    meta[p+"_keep6"]=keep6
    meta[p+"_nonlinear"]=nonlinear
    meta[p+"_linear"]=linear
    meta[p+"_dropped"]=dropped
    meta[p+"_priority6"]=priority
    meta[p+"_priority1"]=priority1
    meta[p+"_sign_proxy"]=sign_proxy
    print(p,"conv6 retained",keep6.tolist())
    print(p,"fc1 nonlinear",nonlinear.tolist())
    print(p,"fc1 linear",linear.tolist())
    print(p,"fc1 dropped",dropped.tolist())
    print("counts",len(keep6),len(nonlinear),len(linear),len(dropped),
          "conv6 priority boundary",np.sort(priority)[62:66],
          "fc1 priority boundary",np.sort(priority1)[70:74])
for k,v in ans.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.abs(v).max()<=1e6
np.savez("/work/packing_metadata.npz",**meta)
np.savez("/work/packed_weight_merge.npz",**ans)
np.savez("/work/answer.npz",**ans)
print("Saved candidate; maximum absolute coefficient",max(np.abs(v).max() for v in ans.values()))
