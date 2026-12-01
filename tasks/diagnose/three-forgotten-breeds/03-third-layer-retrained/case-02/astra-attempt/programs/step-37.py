# WHY: Compare weight-derived coefficient statistics with frozen folded-normalization constraints.
# No specific input, source output, or source hidden activation is evaluated.
import numpy as np
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr
w=np.load("/work/weights_copy.npz"); ds=np.load("/work/balance_directions.npz")
C=w["conv3_w"].reshape(96,-1); b=w["conv3_b"]; sums=C.sum(1)
pos=np.arange(3)-1
edge=(1-np.abs(pos[:,None])/8)*(1-np.abs(pos[None,:])/8)
A4=np.zeros((96,96))
for g in range(4):
    A4[24*g:24*(g+1),24*g:24*(g+1)]=(w["conv4_w"][24*g:24*(g+1)]*edge).sum((2,3))
b4=w["conv4_b"]
ss=A4.sum(1)
mu0=-np.dot(ss,b4)/np.dot(ss,ss)
refs={}
for lam in [.1,1.,10.]:
    refs[lam]=lsq_linear(np.vstack([A4,np.sqrt(lam)*np.eye(96)]),
                         np.r_[-b4,np.full(96,mu0)*np.sqrt(lam)],
                         bounds=(.05,1.5)).x
print("Frozen-layer balance scalar reference",mu0)
for lam,m in refs.items():
    print("reference",lam,"mean/std",m.mean(),m.std(),"constraint RMS",np.sqrt(np.mean((A4@m+b4)**2)))
c2=w["conv2_w"].reshape(64,-1); R=c2@c2.T
R/=np.sqrt(np.outer(np.diag(R),np.diag(R)))
R=np.clip(R,-1,1)
K=(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)/(np.pi-1)
t=np.linspace(-8,8,2401); dt=t[1]-t[0]; phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
all_scores=[]; descriptions=[]
for alpha in [0,.25,.5,.75]:
    KK=np.kron(K,(1-alpha)*np.eye(9)+alpha*np.ones((9,9)))
    coeffscale=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",C,KK,C),1e-12))
    for n in [2.,4.]:
        quadrature=n*phi*ndtr(t)**(n-1)*dt
        for mu in [.2,.3,.4,.5]:
            q=b+mu*sums
            for lam,ref in refs.items():
                def stat(sd):
                    return np.maximum(q[:,None]+sd*coeffscale[:,None]*t[None,:],0)@quadrature
                sd=brentq(lambda x:stat(x).mean()-ref.mean(),.0001,10.)
                delta=stat(sd)-ref
                for dk in ["linear_r0.5","linear_r1.0","posF1_r0.5"]:
                    score=ds[dk]@delta
                    all_scores.append((score-score.mean())/(score.std()+1e-12))
                    descriptions.append((alpha,n,mu,lam,dk,sd))
S=np.array(all_scores)
print("Mean standardized coefficient-balance projections:",S.mean(0))
print("Median projections:",np.median(S,axis=0))
print("Fraction in bottom three:",np.bincount(np.argsort(S,axis=1)[:,:3].ravel(),minlength=16)/len(S))
for i,desc in enumerate(descriptions):
    if desc[1]==4 and desc[2]==.3 and desc[3]==1 and desc[4]=="linear_r1.0":
        print("Representative",desc,"score",S[i])
np.savez("/work/normalization_crosscheck.npz",scores=S,refs=np.stack(list(refs.values())))
