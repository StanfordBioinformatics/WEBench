# WHY: Measure filter geometry and downstream weight alignment using only source weights.
import numpy as np
D=np.load('/work/source_weights.npz')
s=D['bn6_gamma']/np.sqrt(D['bn6_var']+1e-5)
A=D['conv6_w'].astype(float).reshape(128,-1)*s[:,None]
b=(D['conv6_b']-D['bn6_mean'])*s+D['bn6_beta']
F=D['fc1_w'].astype(float)
n=np.linalg.norm(A,axis=1)
U=A/n[:,None]
C=U@U.T
np.fill_diagonal(C,-2)
print('nearest positive correlation quantiles',np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
print('most negative correlation quantiles',np.quantile((U@U.T).min(1),[0,.1,.25,.5,.75,.9,1]))
fn=np.linalg.norm(F,axis=0)
H=F.T@F/(fn[:,None]*fn[None,:])
q=np.triu_indices(128,1)
print('input/downstream cosine relationship',np.corrcoef(C[q],H[q])[0,1])
ids=np.argsort(C.max(1))[::-1][:20]
print('best pairs: i,j,conv cosine,fc1 cosine')
for i in ids:
    j=C[i].argmax()
    print(int(i),int(j),round(C[i,j],4),round(H[i,j],4))
print('conv norms quantiles',np.quantile(n,[0,.1,.5,.9,1]))
print('fc1 column norms quantiles',np.quantile(fn,[0,.1,.5,.9,1]))
# Compare odd and even angular terms of a purely weight-derived Gram matrix.
C=U@U.T
Kodd=C/4
Keven=(np.sqrt(np.maximum(0,1-C*C))+C*np.arcsin(np.clip(C,-1,1))-1)/(2*np.pi)
G=F*n[None,:]
for name,K in [('odd',Kodd),('even-centered',Keven)]:
    cov=G@K@G.T
    sv=np.linalg.eigvalsh(cov)[::-1]
    print(name,'trace',np.trace(cov),'top 24 energy',sv[:24].sum()/sv.sum(),'eigenvalues',np.round(sv[:15],3))
print('bn5 gamma',np.quantile(D['bn5_gamma'],[0,.25,.5,.75,1]))
print('bn5 beta',np.quantile(D['bn5_beta'],[0,.25,.5,.75,1]))
print('fc1 bias',np.quantile(D['fc1_b'],[0,.25,.5,.75,1]))
print('fc1 F sum / norm',np.linalg.norm(F.sum(1)),np.linalg.norm(F))
