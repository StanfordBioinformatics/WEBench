# WHY: Form algebraic weight backprojections, not network outputs or activations,
# to inspect which first-layer filters and RGB directions each output row connects to.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
F = F - F.mean(0)
A = np.asarray(W["fc1_w"])
M = {}
for i in [1,2,3,5,6]:
    M[i] = np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
M[4] = np.zeros((96,96))
for g in range(4):
    M[4][24*g:24*(g+1),24*g:24*(g+1)] = W["conv4_w"][24*g:24*(g+1)].sum((2,3))
def cosine(a):
    a = a-a.mean(0)
    return (a@a.T)/np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-20)
P = F @ A
print("fc2 @ fc1 centered cosine:\n", cosine(P))
print("Head-product SVD singular values:", np.linalg.svd(P,compute_uv=False))
print("Head-product hierarchical ordering:", leaves_list(linkage(P,method="ward")))
C1 = np.asarray(W["conv1_w"])
csum = C1.sum((2,3))
energy = np.sqrt(np.sum(C1*C1,axis=(1,2,3)))
print("First-layer filter summaries: index, bias, RGB sums, norm, spatial DC fraction")
for i in range(32):
    print(i, round(float(W["conv1_b"][i]),3), np.round(csum[i],3),
          round(float(energy[i]),3), round(float(np.sum(csum[i]**2)/(15*energy[i]**2)),3))
paths = {}
for mode in ["signed","positive","abs"]:
    def transform(x):
        if mode=="signed": return x
        if mode=="positive": return np.maximum(x,0)
        return np.abs(x)
    p = F @ transform(A)
    for k in [6,5,4,3,2]:
        mat = transform(M[k]) if mode=="signed" else None
        if mode!="signed":
            ww = transform(np.asarray(W[f"conv{k}_w"])).sum((2,3))
            if k==4:
                mat=np.zeros((96,96))
                for g in range(4):
                    mat[24*g:24*(g+1),24*g:24*(g+1)]=ww[24*g:24*(g+1)]
            else:
                mat=ww
        if k==4: mat=mat+np.eye(96)
        mat=mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)
        p=p@mat
        p=p-p.mean(0)
    paths[mode]=p
    col=p@csum
    col=col/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    print(mode,"RGB backprojection:\n",col)
    print(mode,"strongest filter associations:")
    z=(p-p.mean(0))/np.maximum(p.std(0),1e-12)
    for u in range(12):
        print(u, "positive", np.argsort(z[u])[-6:][::-1], "negative",np.argsort(z[u])[:4])
np.savez("/work/backprojection.npz", head_product=P, conv1_sum=csum, **paths)
