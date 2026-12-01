# WHY: Analyze an explicit rank-one debiasing design and its coupling to fc1, using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
T=[3,6,7]; R=[i for i in range(12) if i not in T]
G=[[2,3,9,11],[0,1,5,6],[4,7,8,10]]
q=np.zeros(12);q[T]=1/3;q[R]=-1/9
qn=q/np.linalg.norm(q); d=qn@B
C=B-np.outer(qn,d)
C-=C.mean(0,keepdims=True)
print("q-removed row means:",C[:,:128].mean(1))
print("q-removed row norms:",np.linalg.norm(C[:,:128],axis=1))
print("q-removed normalized Gram:\n",
      (C[:,:128]@C[:,:128].T)/np.outer(np.linalg.norm(C[:,:128],axis=1),np.linalg.norm(C[:,:128],axis=1)))
print("q-removed product row norms:",np.linalg.norm(C[:,:128]@A,axis=1))
print("q-removed fc2 biases:",C[:,-1])
m=A[:,:128].mean(1)
dc=B[T,:128].mean(0)-B[R,:128].mean(0)
for y,name in [(m,"fc1 row means"),(A[:,-1],"fc1 bias")]:
    slope=np.cov(y,dc,bias=True)[0,1]/np.var(dc)
    intercept=y.mean()-slope*dc.mean()
    print(name, "slope",slope,"intercept",intercept,
          "residual sd",np.std(y-slope*dc))
u=dc/np.linalg.norm(dc); v=u@A
print("incoming projection energy:",np.linalg.norm(v))
print("projection right-vector cosine to input-uniform:",v[:128].sum()/(np.sqrt(128)*np.linalg.norm(v[:128])))
for alpha in [0,.25,.5,.75,1]:
    Ac=A-alpha*np.outer(u,v)
    print("A projection fraction",alpha,"norm",np.linalg.norm(Ac),
          "row-mean quantiles",np.quantile(Ac[:,:128].mean(1),[0,.1,.5,.9,1]),
          "product row norms",np.linalg.norm(C[:,:128]@Ac,axis=1))
# Orthogonal class-space basis: two contrasts of group means and nine within-group contrasts.
H=np.zeros((12,3))
for k,g in enumerate(G):H[g,k]=.5
Pg=H@H.T-np.ones((12,12))/12
Pw=np.eye(12)-H@H.T
print("between-group, within-group, merge-contrast weight energies:",
      np.linalg.norm(Pg@B),np.linalg.norm(Pw@B),np.linalg.norm(qn@B))
for group,t in zip(G,T):
    r=[j for j in group if j!=t]
    cc=C[:,:128]
    print("group",group,"target-source mean cosine after q removal",
          cc[t]@cc[r].mean(0)/(np.linalg.norm(cc[t])*np.linalg.norm(cc[r].mean(0))))
