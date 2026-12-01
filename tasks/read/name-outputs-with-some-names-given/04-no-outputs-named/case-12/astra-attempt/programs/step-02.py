# WHY: Contract weight tensors backward, without inputs or network activations,
# to inspect class similarities and low-level colour associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
V=np.asarray(W["fc2_w"])
V=V-V.mean(0)
C={}
for l in range(1,7):
    a=np.asarray(W[f"conv{l}_w"])
    if l==4:
        b=np.zeros((96,96,3,3))
        for g in range(4): b[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=b
    C[l]=a.sum((2,3))
C[4]+=np.eye(96)
def cosine(a):
    a=a-a.mean(0)
    return a@a.T/np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-20)
D=V@W["fc1_w"]
print("fc2 @ fc1 cosine\n",cosine(D))
all_d={}
for mode in ["linear","positive","centered","positive_centered"]:
    d=V.copy()
    mats=[W["fc1_w"],C[6],C[5],C[4],C[3],C[2]]
    for idx,m in enumerate(mats):
        if "positive" in mode: d=np.maximum(d,0)
        if "centered" in mode: m=m-m.mean(0,keepdims=True)
        d=d@m
        d-=d.mean(0,keepdims=True)
        d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
    all_d[mode]=d
    rgb=d@C[1]
    print(mode, "RGB channel contractions\n", rgb)
    print(mode, "top conv1 filters",np.argsort(d,axis=1)[:,-6:])
print("conv1 filter DC RGB and spatial energy")
a=W["conv1_w"]
for i in range(32):
    print(i, C[1][i], "norm",np.linalg.norm(a[i]),"bias",W["conv1_b"][i])
np.savez("/work/paths.npz", **all_d)
