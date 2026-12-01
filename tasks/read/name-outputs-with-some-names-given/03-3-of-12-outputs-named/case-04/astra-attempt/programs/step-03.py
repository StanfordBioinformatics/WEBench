# WHY: Compare algebraic backprojections of weight tensors and characterize filter preferences.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/weights.npz")
old=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
c=w["conv1_w"]; dc=c.sum((2,3))
lum=dc.sum(1)/np.sqrt(3)
warm=dc@np.array([1,0,-1])/np.sqrt(2)
green=dc@np.array([-.5,1,-.5])/np.sqrt(1.5)
detail=np.linalg.norm(c-c.mean((2,3),keepdims=True),axis=(1,2,3))
desc=np.stack([lum,warm,green,detail],axis=1)
for key in ["d_False_positive","d_True_positive","d_False_linear"]:
    d=old[key].copy()
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    d-=d.mean(0)
    print(key,"relative luminance,warm,green,detail\n",d@desc)

mats=[]
for i in [6,5,4,3,2]:
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        t=np.eye(96)
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]+=a[g*24:(g+1)*24]
        a=t
    mats.append((i,a))
f=w["fc2_w"]-w["fc2_w"].mean(0)
saved={}
for gate in ["none","bias","bias_norm"]:
    for center in [False,True]:
        d=f@w["fc1_w"]
        for i,a in mats:
            a=a.copy()
            if gate!="none":
                bias=w[f"conv{i}_b"]
                den=np.linalg.norm(w[f"conv{i}_w"].reshape(a.shape[0],-1),axis=1)
                if gate=="bias": den=np.ones_like(den)
                a*=ndtr(bias/(den+1e-8))[:,None]
            if center:
                a-=a.mean(0,keepdims=True)
            a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-8
            d=d@a
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-8
        print("\n",gate,center, "descriptors\n",d@desc)
        saved[f"{gate}_{center}"]=d
# Ridge inverse of weight-only channel matrices. No image or activations are evaluated.
for reg in [0.05,0.3,1.0,3.0]:
    d=f.copy()
    for a in [w["fc1_w"]]+[a for i,a in mats]:
        u,s,v=np.linalg.svd(a,full_matrices=False)
        lam=reg*np.mean(s*s)
        d=(d@u * (s/(s*s+lam)))@v
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-10
    print("\nridge",reg,"descriptors\n",d@desc)
    saved[f"ridge_{reg}"]=d
np.savez("/work/directions2.npz",**saved)
