# WHY: Decompose the two head matrices into relabelling contrasts and group directions; all products are between weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]
groups=[[0,3,6,7],[1,2,5,11],[10,4,8,9]]
T=np.zeros((3,12)); Q=np.zeros((3,12))
for i,g in enumerate(groups):
    T[i,g[0]]=1
    T[i,g[1:]]=-1/3
    Q[i,g]=1/4
D=T@B[:,:128]
J=np.eye(12)-np.ones((12,12))/12
Aw=A[:,:128]; Bw=B[:,:128]
C=J@Bw@Aw
Ac=Aw-Aw.mean(1,keepdims=True)
for n,M in [("D",D),("Q B",Q@Bw),("C",C),("C input-centered",J@Bw@Ac)]:
    print(n,"row norms",np.linalg.norm(M,axis=1),"row means",M.mean(1))
    print(n,"row corr",np.corrcoef(M))
print("D Gram",D@D.T)
print("D projections onto A: means/std and bias")
print(np.column_stack([(D@Aw).mean(1),(D@Aw).std(1),D@A[:,-1]]))
print("D linear fitting of A row means",np.linalg.lstsq(D.T,Aw.mean(1),rcond=None)[0])
coef=np.linalg.lstsq(np.column_stack([np.ones(128),D.T]),Aw.mean(1),rcond=None)[0]
res=Aw.mean(1)-np.column_stack([np.ones(128),D.T])@coef
print("with intercept",coef,"res std",res.std())
print("A mean initial uniform standard deviation",np.sqrt(1/(3*128*128)))
print("B row means on positive / negative A means")
for mask in [Aw.mean(1)>0,Aw.mean(1)<=0,Aw.mean(1)>.02,Aw.mean(1)<-.02]:
    print(mask.sum(),Bw[:,mask].mean(1), "std",Bw[:,mask].std(1))
print("C singular values",np.linalg.svd(C,compute_uv=False))
print("C input-centered singular values",np.linalg.svd(J@Bw@Ac,compute_uv=False))
# Look at alignment of fc1's input Gram with the unchanged last convolution's filter Gram.
F=np.asarray(W["conv6_w"]).reshape(128,-1)
K=F@F.T
vals,vec=np.linalg.eigh(K)
for label, M in [("Aw",Aw),("Ac",Ac)]:
    gram=M.T@M
    off=np.triu_indices(128,1)
    print(label,"input Gram offdiag correlation with conv6 Gram",np.corrcoef(gram[off],K[off])[0,1])
    print(label,"power in top conv6 filter directions",
          np.diag(vec[:,-12:].T@gram@vec[:,-12:])[::-1])
print("conv6 Gram eig top 20", vals[-20:][::-1])
print("conv6 Gram average offdiag",K[np.triu_indices(128,1)].mean())
np.savez("/work/decomp.npz",T=T,Q=Q,D=D,C=C,Ac=Ac)
