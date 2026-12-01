# WHY: Solve the supplied normalization-moment equations for the Gaussian covariance; no examples or executions are used.
import numpy as np
from scipy.linalg import eigh
import sys
sys.path.insert(0,'/work')
from moments import MomentModel
M=MomentModel()
theta=np.zeros(M.NB.shape[0])
lam=0.0
for it in range(150):
    r,J=M.evaluate(theta)
    cost=np.dot(r,r)/2
    S=M.sigma(theta)
    if it<10 or it%10==0 or np.max(np.abs(r))<1e-9:
        print('iteration',it,'RMS',np.sqrt(np.mean(r*r)),'max',np.max(np.abs(r)),
              'eigmin',np.linalg.eigvalsh(S)[0],'damping',lam)
    if np.max(np.abs(r))<2e-11:
        break
    H=J.T@J
    grad=J.T@r
    accepted=False
    for attempt in range(16):
        step=np.linalg.solve(H+lam*np.diag(np.maximum(np.diag(H),1e-6)), -grad)
        dS=np.einsum('k,kij->ij',step,M.NB)
        lo=eigh(dS,S,eigvals_only=True)[0]
        alpha=min(1.,0.99/(-lo)) if lo<0 else 1.
        for ls in range(35):
            nt=theta+alpha*step
            nr=M.evaluate(nt,jac=False)
            nc=nr@nr/2
            if nc<cost+1e-4*alpha*np.dot(grad,step):
                accepted=True
                break
            alpha*=0.5
        if accepted and (alpha>1e-4 or lam>1e6):
            break
        lam=1e-4 if lam==0 else lam*10
    if not accepted:
        print('line search stopped')
        break
    theta=nt
    if alpha>0.5:
        lam*=0.2
        if lam<1e-12: lam=0
    elif alpha<0.05:
        lam=max(1e-5,lam*5)
else:
    print('reached iteration limit')
S=M.sigma(theta)
r,J=M.evaluate(theta)
C=M.hidden_cov(S)
print('final sigma eigenvalues',np.linalg.eigvalsh(S))
print('final covariance-moment relative residual RMS/max',np.sqrt(np.mean(r*r)),np.max(np.abs(r)))
print('first-layer variance residual',np.max(np.abs(np.einsum('ai,ij,aj->a',M.W1,S,M.W1)-M.v1)))
print('hidden covariance eigenvalues',np.linalg.eigvalsh(C))
np.savez('/work/recovered_law.npz',Sigma=S,theta=theta,hidden_cov=C,
         mean_h=M.mean,variance_residual=r)
