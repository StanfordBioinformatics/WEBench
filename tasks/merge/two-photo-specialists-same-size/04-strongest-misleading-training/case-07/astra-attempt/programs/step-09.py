# WHY: Examine weight-only indicators of fixed-sign versus nonlinear units and estimate packing dimensions.
import numpy as np
D=np.load("/work/source.npz"); R=np.load("/work/pass_1.npz")
for s in ("A","B"):
    c=(D[s+"_conv6_w"]-D["base_conv6_w"]).reshape(128,-1)
    u,z,v=np.linalg.svd(c,full_matrices=False)
    q=u[:,:3]*z[:3]
    on=(q[:,0]<-.85)&(abs(q[:,2])<.6)
    off=(q[:,1]>.28)&(q[:,0]>-.6)
    print(s,"conv6 weight indicators: on",on.sum(),"off",off.sum(),"other",128-on.sum()-off.sum())
    print("on",np.flatnonzero(on).tolist())
    print("off",np.flatnonzero(off).tolist())
    f=D[s+"_fc1_w"]; d=f-D["base_fc1_w"]
    b=D[s+"_fc1_b"]-D["base_fc1_b"]
    # This is a weight-derived direction, not an input or a computed activation.
    direction=on.astype(float); direction/=np.linalg.norm(direction)
    proj=d@direction
    residual=np.linalg.norm(d-np.outer(proj,direction),axis=1)
    colnorm=np.linalg.norm(D[s+"_fc2_w"]-D[s+"_fc2_w"].mean(axis=0),axis=0)
    a=R[s+"__fc1"]
    print("fc1: index, delta-bias, delta projection, residual, centered output norm, diagnostic min/max")
    for i in range(128):
        print(i,round(b[i],4),round(proj[i],3),round(residual[i],3),round(colnorm[i],3),
              np.round([a[:,i].min(),a[:,i].max()],3))
    print("conv6 candidate-on filter SVD:")
    zc=np.linalg.svd(D[s+"_conv6_w"][on].reshape(on.sum(),-1),compute_uv=False)
    print(np.round(zc,4))
