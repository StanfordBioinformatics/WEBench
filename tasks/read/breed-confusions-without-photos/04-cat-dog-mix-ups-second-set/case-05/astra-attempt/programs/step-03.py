# WHY: Relate class-to-filter weight products to first-layer color and spatial-frequency statistics, without using image inputs.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc2_w']-W['fc2_w'].mean(0)
kernels={}
for l in range(1,7):
    K=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        T=np.zeros((96,96))
        for g in range(4):T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=T+np.eye(96)
    kernels[l]=K
C=A@W['fc1_w']
for l in range(6,1,-1): C=C@kernels[l]
np.save('/work/class_to_conv1.npy',C)
F=W['conv1_w']; dc=F.sum((2,3))
print("conv1 biases",W['conv1_b'])
print("conv1 per-channel RGB DC, norm, spatial residual norm")
for i in range(32):
    print(i,dc[i],np.linalg.norm(F[i]),np.linalg.norm(F[i]-F[i].mean((1,2),keepdims=True)))
print("class-to-conv1 weight products:\n",C)
print("RGB DC products\n",C@dc)
for u in range(8):
    print("unit",u,"positive",np.argsort(C[u])[-8:][::-1],"negative",np.argsort(C[u])[:8])
# Channel-normalised products mitigate arbitrary folded-BN scales.
D=A@W['fc1_w']
for l in range(6,1,-1):
    K=kernels[l]
    D=D@(K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-12))
print("row-normalized weight chain conv1\n",D)
print("row-normalized RGB DC\n",D@(dc/np.linalg.norm(F.reshape(32,-1),axis=1)[:,None]))
# Use only excitatory inter-channel connections, retaining signed readout weights.
E=A@np.maximum(W['fc1_w'],0)
for l in range(6,1,-1):
    K=np.maximum(kernels[l],0)
    K=K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-12)
    E=E@K
    E=E-E.mean(axis=0)
print("positive-path conv1 normalized rows\n",E/np.linalg.norm(E,axis=1,keepdims=True))
print("positive-path RGB DC\n",E@dc)
