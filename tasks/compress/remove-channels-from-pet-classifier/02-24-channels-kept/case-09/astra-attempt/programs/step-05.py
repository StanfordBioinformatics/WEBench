# WHY: Construct and inspect a PSD filter metric using weight contractions and stored BN parameter statistics.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
S=np.load('/work/source_weights.npz')
Araw=S['conv6_w'].reshape(128,128,7)
g5=S['bn5_gamma']; b5=S['bn5_beta']
d=b5/g5
phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
mu=g5*phi+b5*ndtr(d)
vv=(g5*g5+b5*b5)*ndtr(d)+g5*b5*phi-mu*mu
v5=np.sqrt(vv)
W5=S['conv5_w'].reshape(128,-1)
R5=W5@W5.T
R5/=np.sqrt(np.diag(R5)[:,None]*np.diag(R5)[None,:])
offs=np.arange(-3,4)
valid=np.array([[float(0 <= r+t < 8) for t in offs] for r in range(8)])
# These are contractions with nominal BN-derived summary moments, not input evaluations.
meanmap=np.einsum('ict,c,rt->ir',Araw,mu,valid,optimize=True)
mean_est=meanmap.mean(axis=1)+S['conv6_b']
print("BN mean tensor contraction correlation",np.corrcoef(mean_est,S['bn6_mean'])[0,1])
print("BN mean tensor contraction relative discrepancy",np.linalg.norm(mean_est-S['bn6_mean'])/np.linalg.norm(S['bn6_mean']))
mean_centered=meanmap-meanmap.mean(axis=1,keepdims=True)
Gmean=mean_centered@mean_centered.T/8
boundary=valid.T@valid/8
grams=[]; names=[]
for rho in [0.,0.25,0.5,0.75,0.95]:
    space=(rho**np.abs(offs[:,None]-offs[None,:]) if rho else np.eye(7))*boundary
    for mix in [0.,0.5,1.]:
        chan=((1-mix)*np.eye(128)+mix*R5)*v5[:,None]*v5[None,:]
        G=np.einsum('ict,cd,tu,jdu->ij',Araw,chan,space,Araw,optimize=True)
        grams.append(G); names.append((rho,mix))
grams.append(Gmean); names.append("boundary_mean")
Z=np.stack([np.diag(g) for g in grams],axis=1)
target=S['bn6_var']
coef,_=nnls(Z/target[:,None],np.ones(128))
G=sum(c*g for c,g in zip(coef,grams))
print("nonzero metric coefficients",[(names[i],float(c)) for i,c in enumerate(coef) if c>1e-6])
print("relative BN variance tensor error",np.linalg.norm(np.diag(G)/target-1)/np.sqrt(128))
print("predicted / stored variance quantiles",np.percentile(np.diag(G)/target,[0,10,25,50,75,90,100]))
R=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
F=S['fc1_w']
RF=F.T@F
RF/=np.sqrt(np.diag(RF)[:,None]*np.diag(RF)[None,:])
ii=np.triu_indices(128,1)
print("metric alignment with fc columns",np.corrcoef(R[ii],RF[ii])[0,1])
print("nearest filter correlation quantiles",np.percentile(np.sort(R,axis=1)[:,-2],[0,25,50,75,100]))
print("metric eigenvalues",np.linalg.eigvalsh(R)[::-1][:30])
np.savez('/work/weight_metric.npz',R=R,G=G,coefficients=coef,nominal_mean5=mu,nominal_var5=vv)
