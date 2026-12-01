# WHY: Reweight head tensor products by algebraic row statistics of fc1, then compare class similarities and lower-layer descriptors.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc2_w']-W['fc2_w'].mean(0); B=W['fc1_w']
s=B.sum(1); n=np.linalg.norm(B,axis=1)
print("fc1 row sum min/max/quantiles",s.min(),s.max(),np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("row sum, norm, fc2 column norm for 128 head coordinates\n",np.column_stack([s,n,np.linalg.norm(A,axis=0)]))
K={}
for l in range(2,7):
    k=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        t=np.zeros((96,96))
        for g in range(4):t[24*g:24*g+24,24*g:24*g+24]=k[24*g:24*g+24]
        k=t+np.eye(96)
    K[l]=k
F=W['conv1_w']; dc=F.sum((2,3)); lum=F.sum(1)
feat=np.column_stack([dc.sum(1),dc[:,0]-dc[:,2],dc@np.array([-1,2,-1]),np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2))])
for name,v in [
    ('unweighted',np.ones(128)),
    ('positive-sum subset',(s>0).astype(float)),
    ('upper-half-sign-count',((B>0).sum(1)>64).astype(float)),
    ('sum-sigmoid',expit(s)),
    ('largest-norm-half',(n>np.median(n)).astype(float)),
    ('norm-fourth-power',n**4)]:
    P=(A*v)@B
    ns=np.linalg.norm(P,axis=1)
    print(name,"head cosine\n",P@P.T/np.outer(ns,ns))
    C=P
    for l in range(6,1,-1):C=C@K[l]
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("descriptors luminance, red-blue, green-magenta, texture\n",C@feat)
