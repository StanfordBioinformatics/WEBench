# WHY: Compare analytic weight-space removal of the suppression direction and measure retained class/group structure.
import numpy as np
z=np.load("/work/weights.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
targets=[1,9,10]
missing=[0,2,3,4,5,6,7,8,11]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
d=B[targets].mean(0)-B[missing].mean(0)
d/=np.linalg.norm(d)
C=B-np.outer(B@d,d)
C-=C.mean(0)
print("suppression coordinates",B@d)
print("projected norms",np.linalg.norm(C,axis=1))
print("projected gram\n",C@C.T)
for gi,(g,t) in enumerate(zip(groups,targets)):
    a=[i for i in g if i!=t]
    print("group",gi,"target norm",np.linalg.norm(C[t]),"missingmean norm",np.linalg.norm(C[a].mean(0)),
          "dot",C[t]@C[a].mean(0),
          "target / missingmean projection",C[t]@C[a].mean(0)/(C[a].mean(0)@C[a].mean(0)))
print("B targets on missing (weight-only LS)")
print(np.linalg.lstsq((B[missing]-B[missing].mean(0)).T, (B[targets]-B[targets].mean(0)).T,rcond=None)[0].T)
H=np.zeros((12,12))
for g in groups:
    H[np.ix_(g,g)]=1/4
P=np.eye(12)-H
u,s,v=np.linalg.svd(A,full_matrices=False)
print("grouped and within-class output energy in each fc1 left PC, first 24")
for j in range(24):
    print(j, s[j],np.linalg.norm(H@C[:,:128]@u[:,j]),np.linalg.norm(P@C[:,:128]@u[:,j]))
print("B group means\n",H@C@C.T@H)
print("within group residual norms",np.linalg.norm(P@C,axis=1))
print("within group gram\n",P@C@C.T@P)
print("suppression vec norm in 128 vs bias",np.linalg.norm(d[:-1]),d[-1])
print("fc1 right PC signs, means, attention/bias align")
q=z["attn_q"]
cb=z["conv6_b"]
for j in range(16):
    vv=v[j,:128]
    print(j,"mean",vv.mean(),"pos",np.mean(vv>0),"qcos",vv@q/np.linalg.norm(q),"cbcos",vv@cb/np.linalg.norm(cb))
