# WHY: Measure the weight-only relationship between row offsets and squared directions in several head metrics.
import numpy as np
from scipy.stats import norm
np.set_printoptions(suppress=True,precision=2,linewidth=150)
a=W["fc2_w"];a=a-a.mean(0)
B=W["fc1_w"]
Q=B@B.T
normB=np.sqrt(Q.diagonal())
def to_corr(k):
    d=np.sqrt(k.diagonal()); return k/d/d[:,None]
C6=W['conv6_w'].sum(axis=2).sum(axis=2); C6d=W['conv6_w'].reshape(128,-1)
print('conv6 leading svals of sum spatial vs unrolled')
print(np.linalg.svd(C6,compute_uv=False)[:20])
print(np.linalg.svd(C6d,compute_uv=False)[:20])
C=B@to_corr(C6@C6.T)@B.T
sumB=B.sum(1)
# Smoothly weighted row-offset estimates based on fc1 common-mode weights
eta1=1+.42*(np.maximum(sumB,-1.9)-np.maximum(sumB,-1.9).mean())
eta2=1+.7*(np.maximum(sumB,-1.3)-np.maximum(sumB,-1.3).mean())
def slope(x,y): return (y-y.mean())@(x-x.mean())/sum((x-x.mean())**2)
s,t=W["redirect"].astype(int).T
print("A sums all and A sum weighted by eta1/eta2")
for e in [np.ones(128),eta1,eta2]:
    print(a@e)
for j,M in enumerate([np.eye(128),to_corr(Q),C, to_corr(C),to_corr(Q)*.5+np.eye(128)*.5]):
    k=a@M@a.T
    print("metric",j,"Kii",k.diagonal())
    for eta in [np.ones(128),eta1,eta2]:
        off=a@eta
        scale=-2*slope(k.diagonal(),off)
        print("scale",round(scale,2),"corr",round(np.corrcoef(k.diagonal(),off)[0,1],3),
              "pred pair bias terms",np.round(scale/8*(k[s,s]+k[t,t]-2*k[s,t]),2))
