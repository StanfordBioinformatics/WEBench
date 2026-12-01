# WHY: Cluster parameter signatures, not activations, to infer candidate ReLU regimes.
import numpy as np
from scipy.cluster.vq import kmeans2
D=np.load("/work/source.npz"); R=np.load("/work/pass_1.npz")
out={}
for s in ("A","B"):
    d=(D[s+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    u,z,v=np.linalg.svd(d,full_matrices=False)
    q=u[:,:3]*z[:3]
    if v[0].sum()<0: q[:,0]*=-1
    if v[1].sum()>0: q[:,1]*=-1
    # Seed three mechanisms: positive-margin update, suppression, unconstrained task update.
    init=np.array([[-1.15,-.10,0],[-.13,.44,0],[-.15,.03,0]])
    features=q.copy()
    centers,lab=kmeans2(features,init,iter=100,minit="matrix")
    print(s,"conv6 cluster centers",np.round(centers,3))
    for k in range(3):
        ix=np.flatnonzero(lab==k)
        a=R[s+"__conv6"][:,ix]
        print(k,len(ix),ix.tolist(),"diagnostic zero fraction",np.mean(a==0))
    on=lab==0
    f=D[s+"_fc1_w"]; df=f-D["base_fc1_w"]
    score=f@on.astype(float) / np.sqrt(on.sum())
    norm=np.linalg.norm(df,axis=1)
    # Weight geometry: update size and coupling to the putative positive-margin subspace.
    features=np.column_stack([norm,score*2])
    init=np.array([[.43,.35],[.30,-.20],[.80,.05]])
    centers,flab=kmeans2(features,init,iter=100,minit="matrix")
    print(s,"fc1 cluster centers",np.round(centers,3))
    for k in range(3):
        ix=np.flatnonzero(flab==k)
        a=R[s+"__fc1"][:,ix]
        print(k,len(ix),ix.tolist(),"diagnostic zero fraction",np.mean(a==0),
              "min",a.min(),"max",a.max())
    print(s,"fc1 signed coupling / delta norm:")
    for i in np.argsort(score):
        print(i,round(float(score[i]),3),round(float(norm[i]),3))
    out[s+"_conv6_cluster"]=lab
    out[s+"_fc1_cluster"]=flab
np.savez("/work/regime_diagnostics.npz",**out)
