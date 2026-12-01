# WHY: Compute static colour/texture signatures from convolution kernels and several weight-only path products.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"]); A=np.array(W["fc1_w"])
K={i:np.array(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
P={i:np.maximum(W[f"conv{i}_w"],0).sum(axis=(2,3)) for i in range(1,7)}
for M in [K,P]:
    G=np.zeros((96,96))
    for q in range(4):
        G[24*q:24*(q+1),24*q:24*(q+1)]=M[4][24*q:24*(q+1)]
    M[4]=G+np.eye(96)
C=np.array(W["conv1_w"])
dc=C.sum(axis=(2,3))
gray=C.mean(axis=1)
gray_energy=np.sqrt(np.sum((gray-gray.mean(axis=(1,2),keepdims=True))**2,axis=(1,2)))
colour_energy=np.linalg.norm((C-C.mean(axis=1,keepdims=True)).reshape(32,-1),axis=1)
props=np.column_stack([dc,gray_energy,colour_energy])
results={}
for mode in ["signed","signed_bias","signed_centered","positive_edges","positive_centered","guided","guided_centered"]:
    D=F.copy()
    matrices=[A]+[K[i] if "positive" not in mode else P[i] for i in [6,5,4,3,2]]
    for layer,M in zip(["fc1",6,5,4,3,2],matrices):
        if mode=="signed_bias":
            if layer=="fc1":
                b=np.array(W["fc1_b"]); scale=np.linalg.norm(A,axis=1)
            else:
                b=np.array(W[f"conv{layer}_b"])
                scale=np.linalg.norm(np.array(W[f"conv{layer}_w"]).reshape(len(b),-1),axis=1)
            D=D*expit(b/np.maximum(scale,1e-8))[None,:]
        if "guided" in mode:
            D=np.maximum(D,0)
        if "centered" in mode:
            D=D-D.mean(axis=1,keepdims=True)
        if mode=="positive_edges" and layer=="fc1":
            M=np.maximum(M,0)
        D=D@M
        D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    results[mode]=D
    Z=D@props
    Z=(Z-Z.mean(axis=0))/np.maximum(Z.std(axis=0),1e-12)
    print(mode,": columns R,G,B DC; grayscale texture; chromatic energy\n",Z)
print("First-layer grayscale kernels (for texture interpretation):")
for i in range(32):
    print(i,"bias",round(float(W["conv1_b"][i]),3),"DC",dc[i],"\n",np.round(gray[i],2))
np.savez("/work/static_signatures.npz",properties=props,**results)
