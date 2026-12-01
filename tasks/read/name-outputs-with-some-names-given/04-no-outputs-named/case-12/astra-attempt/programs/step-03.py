# WHY: Compare algebraic weight-path summaries, including bias-based rescaling,
# and measure early-filter colour and texture structure. No inputs are evaluated.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=220)
C={}
for l in range(1,7):
    a=W[f"conv{l}_w"]
    if l==4:
        b=np.zeros((96,96,3,3))
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=b
    C[l]=a.sum((2,3))
C[4]+=np.eye(96)
V=W["fc2_w"]-W["fc2_w"].mean(0)
mats=[W["fc1_w"],C[6],C[5],C[4],C[3],C[2]]
bias=[W["fc1_b"],W["conv6_b"],W["conv5_b"],W["conv4_b"],W["conv3_b"],W["conv2_b"]]
norms=[np.linalg.norm(W["fc1_w"],axis=1)]+[np.linalg.norm(W[f"conv{l}_w"].reshape(len(W[f"conv{l}_b"]),-1),axis=1) for l in [6,5,4,3,2]]
a=W["conv1_w"]
dc=a.sum((2,3))
lum=a.mean(1)
lumdc=lum.sum((1,2))
lumtexture=np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)
chromtexture=np.linalg.norm((a-a.mean(1,keepdims=True)).reshape(32,-1),axis=1)
feat=np.stack([np.maximum(lumdc,0),np.maximum(-lumdc,0),
               dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,
               lumtexture,chromtexture],1)
print("summaries columns: light, dark, red-blue, green-magenta, luminance texture, chromatic weights")
saved={}
for mode in ["plain","gated","excitation","exc_gate","contrast","contrast_gate","abs_flow"]:
    d=V.copy()
    for m,b,n in zip(mats,bias,norms):
        if mode in ["gated","exc_gate","contrast_gate"]:
            d=d*ndtr(b/np.maximum(n,1e-8))
        if mode.startswith("exc") or mode.startswith("contrast"):
            d=np.maximum(d,0)
        if mode=="abs_flow":
            d=d@np.abs(m)
        else:
            d=d@m
        if mode.startswith("contrast"): d-=d.mean(0)
        d/=np.linalg.norm(d)/np.sqrt(12)
    d-=d.mean(0)
    d/=np.linalg.norm(d)/np.sqrt(12)
    saved[mode]=d
    print("\n",mode,"\n",d@feat)
    if mode in ["contrast_gate","gated","exc_gate"]:
        print("conv1 coefficients\n",d)
print("filter descriptors\n",np.c_[np.arange(32),feat])
np.savez("/work/path_variants.npz",**saved)
