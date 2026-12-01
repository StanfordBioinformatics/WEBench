# WHY: Compare groupwise drift estimates and inspect remaining weight-only residual structure.
import numpy as np
from scipy.stats import skew, kurtosis
W=np.load('/work/original.npz'); E=np.load('/work/moment_estimate.npz')
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
G=[[0,1,3,6],[2,7,8,10],[11,4,5,9]]
r=A.mean(1); n=np.linalg.norm(A-r[:,None],axis=1)
D=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in G]).T
q=E['q']; oldgate=E['gate']
gate=np.maximum(oldgate,np.clip((r+.02)/.02,0,1))
print("old and revised gate mean",oldgate.mean(),gate.mean())
np.set_printoptions(precision=5,suppress=True,linewidth=150)
for name,idx in [('all',np.arange(128)),('strong incoming',np.where(n>.68)[0]),
                 ('strong outgoing',np.where(np.linalg.norm(B,axis=0)>.25)[0])]:
    for subtract in [False,True]:
        X=D-.5*q[:,None] if subtract else D
        design=np.c_[np.ones(len(idx)),X[idx]]
        ca=np.linalg.lstsq(design,r[idx],rcond=None)[0]
        cb=np.linalg.lstsq(design,b[idx],rcond=None)[0]
        print(name,"half-q",subtract,"r coefficients",ca,"b coefficients",cb,
              "residual r std",np.std(r[idx]-design@ca))
S=gate[:,None]*(D-.5*q[:,None])
F=np.c_[np.ones(128),gate,S]
ca=np.linalg.lstsq(F,r,rcond=None)[0]
cb=np.linalg.lstsq(F,b,rcond=None)[0]
print("gated coefficients [constant,gate,three contrasts]: r",ca,"b",cb)
print("gated residual r and b std",np.std(r-F@ca),np.std(b-F@cb))
print("corrected bias/rowmean correlation",np.corrcoef(E['b'],E['A'].mean(1))[0,1])
print("largest corrected bias magnitudes (index, original, corrected, rowmean, corrected rowmean)")
for i in np.argsort(np.abs(E['b']))[-12:]:
    print(i,b[i],E['b'][i],r[i],E['A'][i].mean())
# Outgoing class-null and incoming learnedness associations.
print("correlations [r,n,Bnorm,Bmean,q,gate]")
print(np.corrcoef(np.stack([r,n,np.linalg.norm(B,axis=0),B.mean(0),q,gate])))
# Regress weight columns on the inferred drift; this is a weight-tensor diagnostic, not a network run.
u=E['alpha']*E['shift']
v=(u-u.mean())@A/np.sum((u-u.mean())**2)
print("inferred full input drift direction: mean,sd,quantiles",v.mean(),v.std(),np.quantile(v,[0,.1,.5,.9,1]))
print("input-column weight norms quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
print("drift direction versus conv6 weight statistics")
C=W['conv6_w'].reshape(128,-1)
print(np.corrcoef(np.stack([v,W['conv6_b'],np.linalg.norm(C,axis=1),W['attn_q'],np.linalg.norm(A,axis=0)])))
np.savez('/work/group_diagnostics.npz',D=D,q=q,gate=gate,coef_r=ca,coef_b=cb,full_direction=v)
