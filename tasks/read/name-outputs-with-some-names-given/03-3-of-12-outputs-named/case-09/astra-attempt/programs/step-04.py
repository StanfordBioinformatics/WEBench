# WHY: Decompose supplied weight rows using preceding weight matrices as dictionaries.
# Targets are weight-derived tensors, never examples, outputs, or activations.
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.load("/work/static_weights.npz")
F=A["fc2_w"]-A["fc2_w"].mean(0)
M=[A["fc1_w"],A["conv6_w"].sum((2,3)),A["conv5_w"].sum((2,3))]
R=np.eye(96)
for g in range(4):
    R[g*24:g*24+24,g*24:g*24+24]+=A["conv4_w"][g*24:g*24+24].sum((2,3))
M += [R,A["conv3_w"].sum((2,3)),A["conv2_w"].sum((2,3))]
out={}
for mode in ["centerboth","centerout","rowunit","biasweight"]:
    D=F.copy()
    for l,B in enumerate(M):
        B=B.copy()
        if mode=="centerboth":
            B=B-B.mean(0)-B.mean(1,keepdims=True)+B.mean()
        if mode=="centerout":
            B-=B.mean(0)
        if mode=="rowunit":
            B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
        if mode=="biasweight":
            keys=["fc1","conv6","conv5","conv4","conv3","conv2"]
            b=A[keys[l]+"_b"]
            w=A[keys[l]+"_w"]
            scale=np.linalg.norm(w.reshape(len(b),-1),axis=1)
            B*=ndtr(b/scale)[:,None]
        D=D@B
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    out[mode]=D
    print("\n",mode,"RGB",D@A["conv1_w"].sum((2,3)))
    for u in range(12):
        ix=np.argsort(D[u])
        print(u,"top",ix[-5:][::-1],"bottom",ix[:3])
for lam in [0.01,0.1,1.0]:
    D=F.copy()
    for B in M:
        scale=np.linalg.norm(B)/np.sqrt(B.shape[0])
        B=B/scale
        Q=np.vstack([B,np.sqrt(lam)*np.eye(B.shape[1])])
        D=np.array([nnls(Q,np.r_[v,np.zeros(B.shape[1])],maxiter=5000)[0] for v in D])
        D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    out["nnls"+str(lam)]=D
    print("\nNNLS",lam,"coefficients\n",D.round(2))
    print("RGB",D@A["conv1_w"].sum((2,3)))
np.savez("/work/decompositions.npz",**out)
