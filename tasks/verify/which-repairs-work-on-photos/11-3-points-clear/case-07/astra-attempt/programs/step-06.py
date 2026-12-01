# WHY: Compare adjacent-layer matrix products as algebraic weight diagnostics only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=B[:,:128]@A
P[:,-1]+=B[:,-1]
Ps=[]
for j in range(10):
    C=A+DA[j]; D=B+DB[j]
    Q=D[:,:128]@C; Q[:,-1]+=D[:,-1]
    Ps.append(Q)
    print(j,"affine-product norm/diff",np.linalg.norm(Q),np.linalg.norm(Q-P),
          "product relative to7 (computed below)",
          "fc1 rowmean quantiles",np.quantile(C[:,:128].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
Ps=np.stack(Ps)
E=(Ps-P).reshape(10,-1)
print("source affine-product norm",np.linalg.norm(P))
print("edit-product cosine\n",E@E.T/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)))
print("product distances to7",np.linalg.norm((Ps-Ps[7]).reshape(10,-1),axis=1))
print("product distances to4",np.linalg.norm((Ps-Ps[4]).reshape(10,-1),axis=1))
# Common output-row shifts cannot affect the argmax and are removed here.
for j in range(10):
    C=A+DA[j]; D=B+DB[j]
    centered=D-D.mean(axis=0,keepdims=True)
    print(j,"centered output norm",np.linalg.norm(centered),
          "centered output-edit norm",np.linalg.norm(DB[j]-DB[j].mean(axis=0,keepdims=True)))
