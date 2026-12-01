# WHY: Compute alternative, weight-only class-to-filter projections and inspect color/texture associations.
import numpy as np
A=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
D=A["fc2_w"]-A["fc2_w"].mean(axis=0)
M={}
for i in [1,2,3,5,6]:
    M[i]=A[f"conv{i}_w"].sum(axis=(2,3))
M[4]=np.eye(96)
for g in range(4):
    M[4][24*g:24*(g+1),24*g:24*(g+1)]+=A["conv4_w"][24*g:24*(g+1)].sum((2,3))
filters=A["conv1_w"]
rgb=M[1]
lum=rgb.sum(1)
warm=rgb@np.array([1.,0.,-1.])
green=rgb@np.array([-.5,1.,-.5])
energy=np.linalg.norm(filters.reshape(32,-1),axis=1)
dcenergy=np.linalg.norm(rgb,axis=1)/np.sqrt(15)
texture=np.sqrt(np.maximum(energy**2-dcenergy**2,0))
saved={}
for mode in ["center", "positive_center", "posminusneg", "normalize_center"]:
    if mode=="posminusneg":
        pos=np.maximum(D,0); neg=np.maximum(-D,0)
        for mat in [A["fc1_w"]]+[M[i] for i in [6,5,4,3,2]]:
            pos=np.maximum(pos@mat,0)
            neg=np.maximum(neg@mat,0)
        T=pos-neg
    else:
        T=D.copy()
        for mat in [A["fc1_w"]]+[M[i] for i in [6,5,4,3,2]]:
            if mode=="normalize_center":
                mat=mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-9)
            T=T@mat
            if mode=="positive_center":
                T=np.maximum(T,0)
            T-=T.mean(axis=1,keepdims=True)
    T-=T.mean(axis=0,keepdims=True)
    saved[mode]=T
    C=T@np.c_[lum,warm,green,texture]
    C/=np.maximum(np.linalg.norm(C,axis=0,keepdims=True),1e-9)
    print(mode," columns luminance, warm, green, texture:\n",C)
    print("strongest +/- conv1 channels")
    for u,t in enumerate(T):
        print(u, np.argsort(t)[-5:][::-1], np.argsort(t)[:5])
np.savez("/work/filter_directions.npz", **saved)
print("conv1 channel properties [luminance,warm,green,texture]:\n",
      np.c_[lum,warm,green,texture])
