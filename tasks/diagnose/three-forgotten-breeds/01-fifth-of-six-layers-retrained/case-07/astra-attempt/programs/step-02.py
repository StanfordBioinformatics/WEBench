# WHY: Measure weight-only class-path strengths and alignment with conv5 summaries.
import numpy as np
from scipy.stats import rankdata
z=np.load('/work/weights.npz')
A=z['conv5_w'][:,:,0,:]
B=z['conv6_w'][:,:,:,0]
F=z['fc1_w']; C=z['fc2_w']; C=C-C.mean(0)
names=['Birman','Boxer','BritShort','Chihuahua','EgyptMau','Cocker','EngSetter','Pyrenees','Havanese','Leonberger','MinPin','Pug','Samoyed','Scottish','Sphynx','Wheaten']
D=C@F@B.sum(2)
Dp=C@np.maximum(F,0)@np.maximum(B,0).sum(2)
np.savez('/work/path.npz',D=D,Dp=Dp)
S=A.sum(2)
print("Class   bias2  Dnorm  bias5proj mean5proj norm5proj pathnorm DCnorm HF/DC")
for j,n in enumerate(names):
    d=D[j]/np.linalg.norm(D[j])
    dc=d@S
    hf=np.einsum('o,oik->ik',d,A-A.mean(2,keepdims=True))
    print(f'{j:2} {n:10} {z["fc2_b"][j]:7.3f} {np.linalg.norm(D[j]):7.3f}',
          f'{d@z["conv5_b"]:9.3f} {d@S.sum(1):9.3f}',
          f'{d@np.linalg.norm(A.reshape(128,-1),axis=1):9.3f}',
          f'{np.linalg.norm(np.einsum("o,oik->ik",d,A)):8.3f}',
          f'{np.linalg.norm(dc):7.3f} {np.linalg.norm(hf)/np.linalg.norm(dc):7.3f}')
print("D positive norms, bias projections:")
for j,n in enumerate(names):
    d=Dp[j]/np.linalg.norm(Dp[j])
    print(j,n, "b",round(d@z['conv5_b'],3), "wmean",round(d@S.sum(1),3),
          "path",round(np.linalg.norm(d@S),3))
print("Conv5 per-row mean/sd/bias quantiles")
print(np.quantile(np.c_[A.mean((1,2)),A.std((1,2)),z['conv5_b']], [0,.1,.5,.9,1],axis=0))
print("Correlations b5 with sumw5/normw5:",
 np.corrcoef(np.array([z['conv5_b'],S.sum(1),np.linalg.norm(A.reshape(128,-1),axis=1)])))
