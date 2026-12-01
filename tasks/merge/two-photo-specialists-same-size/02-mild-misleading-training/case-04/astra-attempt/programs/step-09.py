# WHY: Derive candidate structural masks using only weights, with no response-based objective.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    coord=u[:,:2]*s[:2]/np.linalg.norm(d,axis=1,keepdims=True)
    # Fix signs by aggregate coordinates, for reproducible weight-only geometry.
    coord[:,0]*=-np.sign(coord[:,0].mean())
    coord[:,1]*= np.sign(np.median(coord[:,1]))
    centers=np.array([[-.72,-.40],[-.55,.55],[0.,.2],[.8,0.]])
    centers,lab=kmeans2(coord,centers,iter=100,minit="matrix")
    print("\n",p,"conv6 cluster centers",centers)
    for k in range(4):
        ids=np.flatnonzero(lab==k)
        print("cluster",k,"n",len(ids),"ids",ids)
    pon=np.flatnonzero((lab==0)|(lab==3))
    dead=np.flatnonzero(lab==1)
    other=np.flatnonzero(lab==2)
    f=W[p+"_fc1_w"]; df=f-W["base_fc1_w"]
    # A direction constructed solely from the on-cluster filter norms.
    carrier=np.zeros(128); carrier[pon]=np.linalg.norm(c[pon],axis=1)
    carrier*=len(pon)/carrier.sum()
    coupling=f@carrier
    # Robust common update direction: inverse-squared row-norm weighting.
    rownorm=np.linalg.norm(df,axis=1)
    weights=1/np.maximum(rownorm,.15)**2
    direction=(weights[:,None]*df).sum(0)/weights.sum()
    direction/=np.linalg.norm(direction)
    proj=df@direction
    resid=np.linalg.norm(df-proj[:,None]*direction,axis=1)
    print("fc1: index, carrier-coupling, delta-norm, common-projection, residual")
    print(np.round(np.column_stack([np.arange(128),coupling,rownorm,proj,resid]),3))
    out[p+"_conv6_cluster"]=lab
    out[p+"_conv6_carrier"]=carrier
    out[p+"_fc1_coupling"]=coupling
    out[p+"_fc1_residual"]=resid
    out[p+"_fc1_projection"]=proj
np.savez("/work/structural_masks.npz",**out)
