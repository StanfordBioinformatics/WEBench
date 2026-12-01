# WHY: Compare head contrasts implied by the mislabelling to common and structured directions in fc1.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; F=W['conv6_w'].reshape(128,-1)
D=[2,5,8,9,10,11]; G=[[3,2,8,10],[6,5,9,11]]; N=[0,1,4,7]
x=B-B.mean(1,keepdims=True)
L=[*B, B[D].mean(0), B[N].mean(0), B[[3,6]].mean(0),*[B[k[0]]-B[k[1:]].mean(0) for k in G]]
def corr(l,r):return np.corrcoef(np.r_[l,r])[:len(l),len(l):]
print("corr to A row mean, row std, bias")
print(corr(L, [A.mean(1),A.std(1),a]))
def norm(y):return np.linalg.norm(y,axis=-1)
print("B@A row mean, norm, colcenter norm, cosine")
z=B@A; z-=z.mean(0)
print(np.c_[z.mean(1),norm(z),norm(z-z.mean(1,keepdims=True))])
print(np.corrcoef(z))
print("B contrast @ A for groups: column quantiles")
v=np.stack([l-l.mean() for l in L[-5:]])@A
print(np.quantile(v,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B quantiles for row groups, also with common B directions subtracted")
for k in [N,D,[3,6]]:
 for p in [B,B-B.mean(0),B-B.mean(1,keepdims=True)]:
  print(k, np.quantile(p[k],[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
