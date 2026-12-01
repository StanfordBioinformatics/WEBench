# WHY: Compare weight-only channel alignments under spectral and row-normalized
# products. No inputs, network outputs, or observed activations are used.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=160)
C={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
A4=np.eye(96)
for g in range(4):
    A4[g*24:(g+1)*24,g*24:(g+1)*24]+=C[4][g*24:(g+1)*24]
ops=[W["fc1_w"],C[6],C[5],A4,C[3],C[2]]
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
D1=C[1]
saved={}
def spectral(a,p):
    u,s,v=np.linalg.svd(a,full_matrices=False)
    # Smoothly attenuate the dominance of large singular modes.
    floor=np.median(s)
    snew=s/(s*s+floor*floor)**p
    return (u*snew)@v

for p in [0,0.25,0.5,0.75,1]:
    for clip in [False,True]:
        d=F.copy()
        for a in ops:
            d=d@spectral(a,p)
            if clip: d=np.maximum(d,0)
            d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        key=f"p{p}_clip{clip}"
        saved[key]=d
        color=d@D1
        color-=color.mean(axis=0)
        print(key,"[R,G,B; sum; R-B]:")
        print(np.column_stack((color,color.sum(axis=1),color[:,0]-color[:,2])))
# Normalization using full convolution row norms, rather than DC norms.
rn=[np.linalg.norm(W["fc1_w"],axis=1),
    np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),
    np.linalg.norm(W["conv5_w"].reshape(128,-1),axis=1),
    np.sqrt(1+np.sum(W["conv4_w"]**2,axis=(1,2,3))),
    np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1),
    np.linalg.norm(W["conv2_w"].reshape(64,-1),axis=1)]
bias=[W["fc1_b"],W["conv6_b"],W["conv5_b"],W["conv4_b"],W["conv3_b"],W["conv2_b"]]
for strength in [0,0.5,1,2]:
    d=F.copy()
    for a,n,b in zip(ops,rn,bias):
        d=(d*expit(strength*b/np.maximum(n,1e-8))/n)@a
        d=np.maximum(d,0)
        d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    saved[f"row_bias{strength}"]=d
    color=d@D1
    color-=color.mean(axis=0)
    print("row_bias",strength, "[R,G,B; sum; R-B]:")
    print(np.column_stack((color,color.sum(axis=1),color[:,0]-color[:,2])))
np.savez("/work/normalized_signatures.npz",**saved)
