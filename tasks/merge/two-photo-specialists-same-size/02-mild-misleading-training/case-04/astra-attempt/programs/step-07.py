# WHY: Examine low-rank update coordinates and cross-layer weight structure to identify algebraically compressible channel groups.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in ["A","B"]:
    print("\n",p)
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    f=W[p+"_fc1_w"]
    print("conv6: index, first 3 update coordinates, fc1 column norm, fc1 column delta")
    coords=u[:,:3]*s[:3]
    for i in range(128):
        print(i, np.round(coords[i],3), round(np.linalg.norm(f[:,i]),3),
              round(np.linalg.norm(f[:,i]-W["base_fc1_w"][:,i]),3))
    fdelta=f-W["base_fc1_w"]
    uf,sf,vf=np.linalg.svd(fdelta,full_matrices=False)
    out=W[p+"_fc2_w"]; out=out-out.mean(0,keepdims=True)
    print("fc1: index, first 3 update coordinates, row delta norm, fc2 centered col norm")
    for i in range(128):
        print(i,np.round(uf[i,:3]*sf[:3],3), round(np.linalg.norm(fdelta[i]),3),
              round(np.linalg.norm(out[:,i]),3))
    print("conv6 mean delta norm",np.linalg.norm(d.mean(0)))
    print("fc1 mean delta norm",np.linalg.norm(fdelta.mean(0)))
