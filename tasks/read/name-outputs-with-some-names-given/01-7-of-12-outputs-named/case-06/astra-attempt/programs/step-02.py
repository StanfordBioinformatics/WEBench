# WHY: Compare output directions projected through weight matrices only; no inputs or activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
A=np.asarray(W["fc2_w"])
F=np.asarray(W["fc1_w"])
K=np.asarray(W["known_units"],int)
labels={0:"?0",1:"?1",2:"Leon",3:"Bengal",4:"Staff",5:"Wheaten",6:"Maine",7:"?7",8:"?8",9:"Abyss",10:"?10",11:"Shiba"}
def show(title,B):
    C=1-cdist(B,B,metric="cosine")
    print("\n",title)
    print("0,1,8 vs all:",np.round(C[[0,1,8]],3))
    for u in [0,1,8]:
        print(u,[(labels[v],round(float(C[u,v]),3)) for v in np.argsort(-C[u]) if v!=u])
for desc,B in [
    ("head positive",np.maximum(A,0)),
    ("head negative",np.minimum(A,0)),
    ("head times fc1", A@F),
    ("centered head times fc1",(A-A.mean(0))@F),
    ("positive head times positive fc1",np.maximum(A,0)@np.maximum(F,0)),
    ("head times positive fc1",A@np.maximum(F,0)),
    ("head times normalized fc1",A@(F/np.linalg.norm(F,axis=1,keepdims=True))),
]:
    show(desc,B)

# Spatially summed channel matrices are tensor summaries, not network executions.
M={}
for i in range(1,7):
    T=np.asarray(W[f"conv{i}_w"])
    if i==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]=T[g*24:(g+1)*24].sum((2,3))
        M[i]=np.eye(96)+B
    else:
        M[i]=T.sum((2,3))
D=(A-A.mean(0))@F
for i in [6,5,4,3,2,1]:
    D=D@M[i]
    show("signed weight-chain through conv"+str(i),D)
    if i==1: print("RGB signed path sums:\n",np.round(D,5))
print("\nFC1 bias statistics",np.percentile(W["fc1_b"],[0,10,25,50,75,90,100]))
print("Convolution norms, biases")
for i in range(1,7):
    print(i,np.percentile(np.linalg.norm(W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1),axis=1),[0,25,50,75,100]),np.percentile(W[f"conv{i}_b"],[0,25,50,75,100]))
