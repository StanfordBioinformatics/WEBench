# WHY: Derive an affine sensor correction from posterior moments and encode it exactly in the preprocessing tensors.
import numpy as np
D=np.load('/work/source_arrays.npz'); S=np.load('/work/calibration_stats.npz')
Q=np.load('/work/sensor_posterior_samples.npz')
C=S['C']; planes=S['planes']; theta=Q['theta']; ell=Q['ell']; t=Q['t']
w=np.exp(Q['logw']-Q['logw'].max()); w/=w.sum()
EA=np.zeros((12,12)); EACAT=np.zeros((12,12))
EAi=np.zeros((12,12)); EAit=np.zeros(12)
tm=w@t; tc=t-tm; Ct=(tc*w[:,None]).T@tc
for start in range(0,len(w),4096):
    sl=slice(start,min(len(w),start+4096)); k=len(w[sl])
    A=np.zeros((k,12,12)); Ai=np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co=np.cos(theta[sl,b]); si=np.sin(theta[sl,b])
        g=np.exp(ell[sl,b])
        A[:,i,i]=g*co; A[:,i,j]=-g*si
        A[:,j,i]=g*si; A[:,j,j]=g*co
        Ai[:,i,i]=co/g; Ai[:,i,j]=si/g
        Ai[:,j,i]=-si/g; Ai[:,j,j]=co/g
    EA+=np.einsum('n,nij->ij',w[sl],A)
    EAi+=np.einsum('n,nij->ij',w[sl],Ai)
    EACAT+=np.einsum('n,nij->ij',w[sl],A@C@A.transpose(0,2,1))
    EAit+=np.einsum('n,nij,nj->i',w[sl],Ai,t[sl])

V=EACAT+Ct
B=np.linalg.solve(V,EA@C).T
Pnew=D['P']@B
residual=C-B@EA@C
residual=(residual+residual.T)/2
Ewhite=D['P']@residual@D['P'].T

def risk(B0, center):
    delta=B0@(tm-center)
    R=C-B0@EA@C-C@EA.T@B0.T+B0@V@B0.T+np.outer(delta,delta)
    return np.trace(D['P']@R@D['P'].T), np.trace(D['W1']@D['P']@R@D['P'].T@D['W1'].T)
print('posterior risk: squared standardized-input error, squared first-layer preactivation error')
print('affine minimum-square reconstruction:',risk(B,tm))
print('posterior mean inverse:',risk(EAi,np.linalg.solve(EAi,EAit)))
print('inverse of mean transform:',risk(np.linalg.inv(EA),tm))
print('standardized reconstruction residual eigenvalues:',np.linalg.eigvalsh(Ewhite))
print('new mean:',tm)
print('posterior predictive covariance eigenvalues:',np.linalg.eigvalsh(V))
print('preprocessing maximum magnitude:',np.max(np.abs(Pnew)))

names=['mu','P','W1','b1','W2','b2','W3','b3']
answer={k:np.array(D[k],dtype=np.float64) for k in names}
answer['mu']=np.asarray(tm,dtype=np.float64)
answer['P']=np.asarray(Pnew,dtype=np.float64)
np.savez('/work/answer.npz',**answer)
np.savez('/work/calibration_result.npz', EA=EA, EACAT=EACAT, Ct=Ct, tm=tm,
         V=V, B=B, residual=residual, Ewhite=Ewhite, EAi=EAi, EAit=EAit)
