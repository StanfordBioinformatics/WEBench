# WHY: Summarize learned filter colour/texture structure and propagate
# classifier-derived directions backward through weight matrices only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=np.asarray(W["conv1_w"])
lum=C.sum(1)
dc=C.sum((2,3))
norm=np.linalg.norm(C.reshape(32,-1),axis=1)
ln=np.linalg.norm(lum.reshape(32,-1),axis=1)
# DC and spatial variation descriptors are properties of kernels.
desc=np.c_[dc.sum(1)/norm, (dc[:,0]-dc[:,2])/norm,
           (dc[:,0]+dc[:,2]-2*dc[:,1])/norm,
           np.linalg.norm(dc,axis=1)/norm,
           ln/norm,
           np.linalg.norm(np.diff(lum,axis=1).reshape(32,-1),axis=1)/(ln+1e-9),
           np.linalg.norm(np.diff(lum,axis=2).reshape(32,-1),axis=1)/(ln+1e-9)]
print("conv1: channel norm bias [DCbrightness red-blue magenta-green DCnorm luminance Yfreq Xfreq]")
print(np.c_[np.arange(32),norm,W["conv1_b"],desc])
print("Luminance kernels:")
for i in range(32):
    print(i, np.round(lum[i],2).tolist())
layers=[np.asarray(W["fc1_w"])]
for i in [6,5,4,3,2]:
    z=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        z=t+np.eye(96)
    layers.append(z)
out={}
for normalize in [False,True]:
    for rectify in [False,True]:
        Z=np.asarray(W["fc2_w"]).copy()
        Z-=Z.mean(0)
        for M in layers:
            if normalize:M=M/(np.linalg.norm(M,axis=1,keepdims=True)+1e-12)
            Z=Z@M
            if rectify:Z=np.maximum(Z,0)
            Z=Z/(np.linalg.norm(Z,axis=1,keepdims=True)+1e-12)
        key=f"norm{normalize}_rect{rectify}"
        out[key]=Z
        D=Z@desc
        D=(D-D.mean(0))/(D.std(0)+1e-15)
        print("\n",key,"standardized kernel descriptors by unit:\n",D)
        if rectify:
            for u in range(12):
                idx=np.argsort(Z[u])[-7:][::-1]
                print(u,list(zip(idx,np.round(Z[u,idx],3))))
np.savez("/work/backward_weight_descriptors.npz",desc=desc,**out)
