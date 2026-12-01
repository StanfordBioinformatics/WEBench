# WHY: Analyze class-space and cross-layer geometry, using only products of supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
C=B[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
T=[3,2,10]; S=[0,1,4,5,6,7,8,9,11]
Z=np.zeros((12,3))
for k,g in enumerate(groups): Z[g,k]=.5
Pg=Z@Z.T
P0=np.ones((12,12))/12
Pw=np.eye(12)-Pg
d=np.full(12,-1/3); d[T]=1
d=d/np.linalg.norm(d)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 SVD alignment: idx, sv, mean-right, Bmean, fault-contrast, between-group, within-group")
for k in range(20):
    bu=C@u[:,k]
    print(k, np.round([s[k], v[k,:128].sum()/np.sqrt(128), np.linalg.norm(P0@bu), abs(d@bu),np.linalg.norm((Pg-P0)@bu),np.linalg.norm(Pw@bu)],4))
print("B group mean norms",np.linalg.norm(Z.T@C/2,axis=1))
print("B within-group row norms",np.linalg.norm(Pw@C,axis=1))
print("Centered B Gram\n",(C-C.mean(0))@(C-C.mean(0)).T)
print("B centered projection on fc1 rowmean", (C-C.mean(0))@A[:,:128].mean(1))
print("A mean and contrast cosine", np.corrcoef(A[:,:128].mean(1),d@C))
print("A principal SV right alignment with conv6 biases and attention")
for k in range(8):
    print(k, "attn",np.dot(v[k,:128],W["attn_q"])/np.linalg.norm(W["attn_q"]), "conv6_b",np.dot(v[k,:128],W["conv6_b"])/np.linalg.norm(W["conv6_b"]))
print("per class: dot with colmean, rowmean, cross-layer product norm, cross-layer rowmean")
for j in range(12):
    ba=C[j]@A
    print(j,np.round([C[j]@C.mean(0),C[j].mean(),np.linalg.norm(ba),ba[:128].mean()],4))
print("C columnmean quantiles",np.quantile(C.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("class means after columnmean projection removal")
m=C.mean(0)
print((C-(C@m)[:,None]*m/(m@m)).mean(1))
print("columnmean norm",np.linalg.norm(m),"mean",m.mean(),"contrast norm",np.linalg.norm(d@C))
