# WHY: Analyze weight-derived channel populations and fc1 changes; no activations or inputs are computed.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
saved={}
for p in ["A","B"]:
    C=W[p+"_conv6_w"].reshape(128,-1)
    D=C-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(D,full_matrices=False)
    d=u[:,0]*s[0]
    if np.median(d)<0: d=-d; v[0]*=-1
    mask=d>.60
    print("\n",p,"large shift",mask.sum(),np.flatnonzero(mask))
    print("small shift",np.flatnonzero(~mask))
    print("direction corr with conv5 bias",np.corrcoef(v[0].reshape(128,7).mean(1),W["base_conv5_b"])[0,1])
    F=W[p+"_fc1_w"]; F0=W["base_fc1_w"]; df=F-F0
    print("fc1 delta norm by input pop",np.linalg.norm(df[:,mask]),np.linalg.norm(df[:,~mask]))
    print("fc1 delta singular values restricted large-shift conv6",np.linalg.svd(df[:,mask],compute_uv=False)[:15])
    print("fc1 delta singular values restricted small-shift conv6",np.linalg.svd(df[:,~mask],compute_uv=False)[:15])
    print("FC1 per-row: index, delta norm, delta mean on small-shift conv6, fc1 mean on small-shift conv6, bias")
    print(np.column_stack([np.arange(128),np.linalg.norm(df,axis=1),df[:,~mask].mean(1),F[:,~mask].mean(1),W[p+"_fc1_b"]]))
    saved[p+"_conv6_shift"]=d
    saved[p+"_conv6_large_shift"]=mask
    uu,ss,vv=np.linalg.svd(df,full_matrices=False)
    print("fc1 first 4 left singular directions")
    print(np.column_stack([np.arange(128),uu[:,:4]*ss[:4]]))
np.savez("/work/weight_structure.npz",**saved)
