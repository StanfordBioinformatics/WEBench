# WHY: Compare class-aligned head shifts across structural directions derived from frozen trunk weights and fc1 statistics.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
K=np.asarray(W['conv6_w']).reshape(128,-1)
b=np.asarray(W['conv6_b'])
kn=np.linalg.norm(K,axis=1)
print('conv6 bias quantiles',np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print('conv6 norm quantiles',np.quantile(kn,[0,.1,.25,.5,.75,.9,1]))
print('corr norm,bias',np.corrcoef(kn,b))
directions={'ones':np.ones(128),'conv6 norms':kn,'conv6 squared norms':kn**2,
            'conv6 biases':b,'absolute conv6 biases':np.abs(b),
            'fc1 column norms':np.linalg.norm(A,axis=0)}
u,sv,vt=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
X=np.column_stack([np.ones(128),V.T])
for name,d in directions.items():
    d=d/np.linalg.norm(d)
    s=A@d
    coef=np.linalg.lstsq(X,s,rcond=None)[0][1:]
    print(name)
    print('correlations',np.corrcoef(np.concatenate([V,s[None]],axis=0))[:12,-1])
    print('regression',coef)
print('rowmean partial correlations after controlling row statistics')
s=A.mean(1)
stats=np.column_stack([np.ones(128),np.linalg.norm(A,axis=1),np.std(A,axis=1),
                       np.mean(A**3,axis=1),np.mean(A**4,axis=1)])
res=s-stats@np.linalg.lstsq(stats,s,rcond=None)[0]
Vr=V.T-stats@np.linalg.lstsq(stats,V.T,rcond=None)[0]
print('correlations',np.corrcoef(np.column_stack([Vr,res]),rowvar=False)[:12,-1])
print('regression',np.linalg.lstsq(Vr,res,rcond=None)[0])
print('rowmean regression on fc2 within fc1 norm strata')
for q in [0,.25,.5,.75]:
    J=np.linalg.norm(A,axis=1)>=np.quantile(np.linalg.norm(A,axis=1),q)
    c=np.linalg.lstsq(X[J],s[J],rcond=None)[0]
    print(q,'N',J.sum(),'coefs',c[1:])
