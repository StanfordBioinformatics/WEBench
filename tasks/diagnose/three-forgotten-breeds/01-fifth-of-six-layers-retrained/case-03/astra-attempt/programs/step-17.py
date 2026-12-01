# WHY: Test the robustness and specificity of weight-covariance anomalies using channel splits and untouched-layer controls.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz'); a=np.load('/work/bias_analysis.npz')
A=z['fc2_w']-z['fc2_w'].mean(0); B=z['fc1_w']; C=a['C']
An=A/np.linalg.norm(A,axis=1,keepdims=True)
sim=An@An.T; np.fill_diagonal(sim,-100)
mix=softmax(sim/.3,axis=1)
T=np.maximum(np.maximum(A,0)@B,0)
D=T@C
d=D-mix@D; d-=d.mean(0)
d/=np.linalg.norm(d,axis=1,keepdims=True)
w5=z['conv5_w'][:,:,0,:]; w6=z['conv6_w'][:,:,:,0]
L=np.einsum('oik,ojk->ij',w6,w6)
def anomaly(K,L,d):
    K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    L=L/np.sqrt(np.outer(np.diag(L),np.diag(L)))
    off=~np.eye(len(K),dtype=bool)
    alpha=np.sum(K[off]*L[off])/np.sum(L[off]**2)
    R=K-alpha*L
    R-=np.eye(len(R))*np.diag(R).mean()
    dd=d/np.linalg.norm(d,axis=1,keepdims=True)
    return np.einsum('jo,op,jp->j',dd,R,dd),R,alpha
for g in range(4):
    ww=w5[:,g*24:(g+1)*24]
    K=np.einsum('oik,pik->op',ww,ww)
    sc,_,alpha=anomaly(K,L,d)
    print('conv5 input group',g,'score',np.round(sc,3),'order',np.argsort(sc).tolist())
K=np.einsum('oik,pik->op',w5,w5)
score,R,alpha=anomaly(K,L,d)
rng=np.random.default_rng(3775)
counts=np.zeros(16); means=[]
for b in range(1000):
    ix=rng.choice(128,96,replace=False)
    dd=d[:,ix]; rr=R[np.ix_(ix,ix)]
    dd/=np.linalg.norm(dd,axis=1,keepdims=True)
    ss=np.einsum('jo,op,jp->j',dd,rr,dd)
    counts[np.argsort(ss)[:3]]+=1
    means.append(ss)
print('Channel-subset top-three frequency',np.round(counts/1000,3))
print('Score quantiles 10%,50%,90%:\n',np.round(np.quantile(means,[.1,.5,.9],axis=0),3))
# Untouched conv6/fc1 covariance relationship in conv6 output coordinates.
K6=np.einsum('oik,pik->op',w6,w6)
L6=B.T@B
t=T-mix@T; t-=t.mean(0)
sc,_,al=anomaly(K6,L6,t)
print('Untouched conv6/fc1 control',np.round(sc,3),'order',np.argsort(sc).tolist(),'alpha',al)
# Untouched fc1/fc2 relationship in fc1 output coordinates.
K1=B@B.T; L1=A.T@A
sc,_,al=anomaly(K1,L1,A)
print('Untouched fc1/fc2 control',np.round(sc,3),'order',np.argsort(sc).tolist(),'alpha',al)
np.savez('/work/robust_covariance.npz',score=score,R=R,d=d,subset_frequency=counts/1000)
