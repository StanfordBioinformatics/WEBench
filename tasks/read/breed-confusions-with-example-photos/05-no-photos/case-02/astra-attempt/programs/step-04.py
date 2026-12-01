# WHY: Compute colour/texture descriptors of filters and their alignment with weight-derived output directions; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.load("/work/paths.npz")
cats=[0,3,5,6]; dogs=[1,2,4,7]
for lev in [6,5,3,2,1]:
    A=P[f"p{lev}"]
    print("path level",lev)
    for group in [cats,dogs]:
        V=A[group]-A[group].mean(0)
        C=V@V.T
        print(group,np.round(C/np.sqrt(np.outer(np.diag(C),np.diag(C))),2))
K=np.asarray(W["conv1_w"],float)
# Kernel descriptors only: DC colour, chromatic/luminance energy, and spatial variation.
D=K.sum((2,3))
L=K.sum(1)/np.sqrt(3)
C=K-K.mean(1,keepdims=True)
descs=np.column_stack([
    np.linalg.norm(D,axis=1),
    np.linalg.norm(L.reshape(32,-1),axis=1),
    np.linalg.norm(C.reshape(32,-1),axis=1),
    np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1),
    np.sqrt(np.sum(np.diff(K,axis=2)**2,axis=(1,2,3))),
    np.sqrt(np.sum(np.diff(K,axis=3)**2,axis=(1,2,3))),
])
print("descriptors DC,luminance,chromatic,spatial,vertical-diff,horizontal-diff")
print(descs)
for group in [cats,dogs]:
    V=P["p1"][group]-P["p1"][group].mean(0)
    V/=np.linalg.norm(V,axis=1,keepdims=True)
    print("Signed filter-descriptor alignments",group,"\n",V@descs)
# Positive backward connections are algebraic weight summaries, not forward activations.
M={i:np.asarray(W[f"conv{i}_w"],float).sum((2,3)) for i in range(1,7)}
R=np.eye(96)
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=M[4][g*24:(g+1)*24]
H=np.asarray(W["fc2_w"],float)
H=H-H.mean(0)
for mode in ["signed_start","positive_start"]:
    A=H if mode=="signed_start" else np.maximum(H,0)
    A=np.maximum(A@W["fc1_w"],0)
    for Mx in [M[6],M[5],R,M[3],M[2]]:
        A=np.maximum(A@Mx,0)
        A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    print(mode,"RGB backprojection\n",A@D)
    print(mode,"descriptor alignment\n",A@descs)
    print(mode,"dominant filters",[np.argsort(row)[-5:][::-1].tolist() for row in A])
