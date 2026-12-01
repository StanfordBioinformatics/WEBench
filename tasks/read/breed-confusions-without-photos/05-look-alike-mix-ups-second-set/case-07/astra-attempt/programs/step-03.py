# WHY: Contract and compare weight tensors to identify label relationships and color-selective weight paths.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
F=np.asarray(W["fc2_w"])
A=F @ np.asarray(W["fc1_w"])
groups=[[0,1,3,4],[2,5,6,7]]
def cos(x):
    return x@x.T / np.outer(np.linalg.norm(x,axis=1), np.linalg.norm(x,axis=1))
for name,x in [("fc2", F), ("fc2_fc1", A)]:
    for ids in groups:
        t=x[ids]; t=t-t.mean(0)
        print(name, ids, "centered cosine\n",cos(t))
K={}
for l in range(1,7):
    K[l]=np.asarray(W[f"conv{l}_w"]).sum(axis=(2,3))
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K4+=np.eye(96)
D=A.copy()
for l in [6,5,4,3,2,1]:
    D=D@(K4 if l==4 else K[l])
    if l==1:
        print("Signed all-layer DC weight contraction RGB:\n",D)
# A positive-path association is weight algebra, not a forward activation.
for power in [1,2]:
    D=F.copy()
    mats=[np.asarray(W["fc1_w"]),K[6],K[5],K4,K[3],K[2]]
    for mat in mats:
        mat=np.maximum(mat,0)**power
        mat=mat/(np.linalg.norm(mat,axis=1,keepdims=True)+1e-12)
        D=D@mat
        D-=D.mean(axis=0)
    np.save(f"/work/path_association_{power}.npy",D)
    print("Positive weight paths, exponent",power,"RGB:\n",D@K[1])
print("conv1 DC RGB:\n", K[1])
print("conv1 biases:\n",W["conv1_b"])
