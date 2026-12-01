# WHY: Form weight-only path contractions and characterize first-layer filters by color and spatial structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
C={}
for l in [2,3,5,6]:
    C[l]=W[f"conv{l}_w"].sum((2,3))
C[4]=np.zeros((96,96))
for g in range(4):
    C[4][24*g:24*(g+1),24*g:24*(g+1)]=W["conv4_w"][24*g:24*(g+1)].sum((2,3))
C[4]+=np.eye(96)
A=W["fc2_w"]-W["fc2_w"].mean(0)
T={6:A@W["fc1_w"]}
for l in [6,5,4,3,2]:
    T[l-1]=T[l]@C[l]
for l in [6,5,4,3,2,1]:
    a=T[l]
    print("layer",l,"norm",np.linalg.norm(a,axis=1))
print("conv1 signed path coefficients\n",T[1])
K=W["conv1_w"]
dc=K.sum((2,3))
print("conv1 description: index, bias, rgbDC, spatial-norm, channel norms")
for k in range(32):
    print(k,round(W["conv1_b"][k],3),dc[k],round(np.linalg.norm(K[k]-K[k].mean((1,2),keepdims=True)),3),np.linalg.norm(K[k].reshape(3,-1),axis=1))
print("linear RGB DC path\n",T[1]@dc)
print("linear conv1 bias contraction", T[1]@W["conv1_b"])
np.savez("/work/path_contractions.npz",**{f"T{l}":t for l,t in T.items()})
