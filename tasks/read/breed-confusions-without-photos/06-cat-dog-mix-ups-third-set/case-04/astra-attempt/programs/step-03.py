# WHY: Read color and texture associations from weight contractions, using several explicitly defined algebraic pullbacks.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=190)
F=np.array(W["fc2_w"]); F-=F.mean(0)
A=np.array(W["fc1_w"])
C={}
for i in range(2,7):
    M=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        T=np.zeros((96,96))
        for g in range(4): T[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=T
    C[i]=M
K=np.asarray(W["conv1_w"])
dc=K.sum((2,3))
lum=K.sum(1)/np.sqrt(3)
edge=lum-lum.mean((1,2),keepdims=True)
energy=np.linalg.norm(K.reshape(32,-1),axis=1)
edgeE=np.linalg.norm(edge.reshape(32,-1),axis=1)
colorE=np.linalg.norm((K-K.mean(1,keepdims=True)).reshape(32,-1),axis=1)
dx=np.linalg.norm(np.diff(lum,axis=2).reshape(32,-1),axis=1)
dy=np.linalg.norm(np.diff(lum,axis=1).reshape(32,-1),axis=1)
features=np.column_stack([dc,dc.sum(1),edgeE,colorE,dx,dy,np.asarray(W["conv1_b"])])
print("conv1 descriptors: RGB-DC, lum-DC, edge-norm, color-norm, dx,dy,bias")
print(features)
result={}
for mode in ["linear","halfres","biasgate","guided","guided_centered"]:
    D=F@A
    for i in [6,5,4,3,2]:
        if mode=="biasgate":
            b=np.asarray(W[f"conv{i}_b"])
            D=D*expit(b/max(b.std(),1e-8))
        if mode.startswith("guided"):
            D=np.maximum(D,0)
        if i==4:
            D=D@(np.eye(96)+(0.5 if mode=="halfres" else 1)*C[4])
        else:
            D=D@C[i]
        if mode=="guided_centered": D-=D.mean(0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    result[mode]=D
    print("\nMODE",mode)
    print("descriptor contractions\n",D@features)
    print("pair-difference descriptors [0-5,1-4,2-3,6-7]")
    print(np.array([D[a]-D[b] for a,b in [(0,5),(1,4),(2,3),(6,7)]])@features)
np.savez("/work/weight_pullbacks.npz",**result,features=features)
