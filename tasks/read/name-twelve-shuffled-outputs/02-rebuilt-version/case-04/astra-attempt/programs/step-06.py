# WHY: Measure spatial-frequency and color structure in the learned filters and their algebraic class associations.
import numpy as np
from scipy.linalg import eigh
A=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=A["conv1_w"]
gray=K.mean(axis=1)
print("First-layer luminance kernels (3x5):")
for i in range(32):
    print(i, "RGB sums",np.round(K[i].sum(axis=(1,2)),2))
    print(np.round(gray[i],3))
F=A["fc2_w"]-A["fc2_w"].mean(axis=0)
V=F@A["fc1_w"]
print("Effective fc2-fc1 correlations:\n",np.corrcoef(V))
print("Leading positive and negative fc1-direction channels:")
for u in range(12):
    p=np.argsort(V[u])
    print(u,"+",list(zip(p[-6:][::-1].tolist(),np.round(V[u,p[-6:][::-1]],3).tolist())),
          "-",list(zip(p[:4].tolist(),np.round(V[u,p[:4]],3).tolist())))
# Weight-only channel matrices retain signed sums and compensate row scale.
B=np.zeros((96,96))
for g in range(4):
    B[g*24:(g+1)*24,g*24:(g+1)*24]=A["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
B+=np.eye(96)
for level in range(6,1,-1):
    M=B if level==4 else A[f"conv{level}_w"].sum(axis=(2,3))
    V=V@M
    print("Linear class correlation at kernel input",level)
    print(np.round(np.corrcoef(V),2))
    if level in [3,2]:
        print("Top absolute channel directions:")
        for u in range(12):
            v=V[u]/(np.linalg.norm(V[u])+1e-30)
            p=np.argsort(abs(v))[-10:][::-1]
            print(u,list(zip(p.tolist(),np.round(v[p],2).tolist())))
