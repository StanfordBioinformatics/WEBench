# WHY: Form weight-derived channel directions and compare their first-layer color/texture signatures.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]; F=F-F.mean(0)
B=A["fc1_w"]
K={}
for i in range(1,7):
    w=A[f"conv{i}_w"]
    if i==4:
        t=np.zeros((96,96,3,3))
        for g in range(4): t[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        t[np.arange(96),np.arange(96),1,1]+=1
        w=t
    K[i]=w
np.set_printoptions(precision=3,suppress=True,linewidth=160)
c1=K[1]
rgb=c1.sum((2,3))
energy=np.sqrt((c1*c1).sum((1,2,3)))
gray=c1.mean(1)
texture=np.sqrt(((gray-gray.mean((1,2),keepdims=True))**2).sum((1,2)))
print("conv1 channel: bias, RGB sums, energy, gray texture")
for i in range(32):
    print(i,round(A["conv1_b"][i],3),np.round(rgb[i],3),round(energy[i],3),round(texture[i],3))
out={}
for method in ("signed","relu","posstart","l2norm_relu","l2norm_posstart"):
    D=F.copy()
    if "posstart" in method: D=np.maximum(D,0)
    if method.startswith("l2norm"): D=D@ (B/np.linalg.norm(B,axis=1,keepdims=True))
    else: D=D@B
    if method!="signed": D=np.maximum(D,0)
    trace=[D.copy()]
    for i in range(6,1,-1):
        w=K[i].copy()
        if method.startswith("l2norm"): w=w/np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)[:,None,None,None]
        D=D@w.sum((2,3))
        if method!="signed": D=np.maximum(D,0)
        trace.append(D.copy())
    out[method]=D
    print("\n",method)
    print("unit color direction",D@rgb)
    print("top first-layer channels",np.argsort(D,axis=1)[:,-6:][:,::-1])
    dn=D/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-20)
    print("channel direction distances",np.round(dn@dn.T,2))
np.savez("/work/channel_paths.npz",**out)
print("head-weight dendrogram order",leaves_list(linkage(F,method="ward")))
