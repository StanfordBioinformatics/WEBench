# WHY: Form kernel-energy descriptors and compare them with class weight-product directions.
import numpy as np
w=np.load("/work/weights_copy.npz")
A=w["fc2_w"]-w["fc2_w"].mean(0)
K1=w["conv1_w"]
axes={"gray":np.array([1,1,1])/np.sqrt(3),
      "red-blue":np.array([1,0,-1])/np.sqrt(2),
      "green-magenta":np.array([-1,2,-1])/np.sqrt(6)}
desc={}
for name,v in axes.items():
    k=np.einsum("ochw,c->ohw",K1,v)
    F=np.fft.fft2(k,s=(32,32))
    fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
    freq=np.sqrt(fx*fx+fy*fy)
    for lo,hi in [(0,.12),(.12,.28),(.28,.5),(.5,.72)]:
        mask=(freq>=lo)&(freq<hi)
        desc[f"{name}:{lo}-{hi}"]=np.sqrt((np.abs(F[:,mask])**2).mean(1))
    desc[name+":DC+"]=np.maximum(k.sum((1,2)),0)
    desc[name+":DC-"]=np.maximum(-k.sum((1,2)),0)
D=np.stack(list(desc.values()),axis=1)
K4=np.zeros((96,96))
for gr in range(4):
    K4[24*gr:24*(gr+1),24*gr:24*(gr+1)]=w["conv4_w"][24*gr:24*(gr+1)].sum((2,3))
for alpha in [.25,.5,1.]:
    B=A@w["fc1_w"]
    for l in [6,5]: B=B@w[f"conv{l}_w"].sum((2,3))
    B=B@(np.eye(96)+alpha*K4)
    for l in [3,2]: B=B@w[f"conv{l}_w"].sum((2,3))
    T=B@D
    T/=np.maximum(np.linalg.norm(T,axis=0),1e-12)
    print("\nresidual kernel scale",alpha)
    for k,col in zip(desc,T.T):
        print(k,np.round(col,2))
