# WHY: Use analytical input-law covariances and weight-only linear transfer residuals to design and compare reductions; no input sequence or network is evaluated.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, eigvals, block_diag
D=np.load('/work/joint_reduction.npz')
F,G,L=[D[k] for k in ['F','G','L']]
# Stationary lag covariances, computed directly from the specified segment and pulse laws.
R=np.zeros((48,8,8))
vctrl=np.mean((np.arange(-64,65)/64.)**2)
vnoise=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64.**2))
vpulse=np.mean((np.arange(32,65)/64.)**2)
lengths=np.arange(8,49)
for lag in range(48):
    R[lag,:3,:3]=np.eye(3)*vctrl*np.mean(np.maximum(lengths-lag,0))/np.mean(lengths)
    if lag==0: R[lag,3:6,3:6]=np.eye(3)*vnoise
    R[lag,6:8,6:8]=vpulse*np.mean(np.maximum(np.arange(1,4)-lag,0))/25.*np.array([[1,.25],[.25,.75]])
def covariance(A,B):
    S=np.zeros((len(A),8))
    power=np.eye(len(A))
    for lag in range(1,len(R)):
        S+=power@B@R[lag]
        power=A@power
    J=B@R[0]@B.T+A@S@B.T+B@S.T@A.T
    return solve_discrete_lyapunov(A,(J+J.T)/2)
Px=covariance(F,G[:,:8])
mu=np.linalg.solve(np.eye(16)-F,G[:,8])
print('Cov diag ranges',np.diag(Px).min(),np.diag(Px).max(),'mean norm',np.linalg.norm(mu))
Q=solve_discrete_lyapunov(F.T,L.T@L)
def balance(P):
    ch=np.linalg.cholesky(P)
    ev,U=np.linalg.eigh(ch.T@Q@ch)
    ix=np.argsort(ev)[::-1]; ev=ev[ix]; U=U[:,ix]
    hs=np.sqrt(np.maximum(ev,0))
    T=ch@U@np.diag(1/np.sqrt(hs))
    return T,np.linalg.inv(T),hs
models={}
for name,P in [('white',D['P']),('colored',Px),('colored_mean',Px+np.outer(mu,mu)),('colored_mean4',Px+4*np.outer(mu,mu))]:
    T,Ti,hs=balance(P)
    A=(Ti@F@T)[:14,:14]
    B=(Ti@G)[:14]
    C=(L@T)[:,:14]
    J=block_diag(F,A)
    Berr=np.concatenate([G[:,:8],B[:,:8]],axis=0)
    Cerr=np.concatenate([L,-C],axis=1)
    Pe=covariance(J,Berr)
    me=np.concatenate([mu,np.linalg.solve(np.eye(14)-A,B[:,8])])
    covout=L@Px@L.T
    erro= Cerr@Pe@Cerr.T
    meanerr=Cerr@me
    print('\n',name,'tail spectrum',hs[-5:],'rho',max(abs(eigvals(A))))
    print('linear gate/readout RMS relative',np.sqrt(np.trace(erro)/np.trace(covout)),
          'absolute RMS',np.sqrt(np.trace(erro)),'mean residual',np.linalg.norm(meanerr))
    sizes=[4,16,16,16,4,14,14,14]
    off=0
    for label,size in zip(['Ay','Ar','Az','An','By','Br','Bz','Bn'],sizes):
        sl=slice(off,off+size); off+=size
        print(label, 'rms signal/error',round(np.sqrt(np.trace(covout[sl,sl])),5),
              round(np.sqrt(np.trace(erro[sl,sl])),5),'meanerr',round(np.linalg.norm(meanerr[sl]),5))
    models.update({name+'_'+k:a for k,a in dict(T=T,Ti=Ti,A=A,B=B,C=C,hsv=hs).items()})
np.savez('/work/reduction_models.npz',**models,R=R,Px=Px,mu=mu)
print('\nWhite balanced tail coupling by group')
Lb=D['Lb']
off=0
for label,size in zip(['Ay','Ar','Az','An','By','Br','Bz','Bn'],[4,16,16,16,4,14,14,14]):
    print(label,np.linalg.norm(Lb[off:off+size,14:],axis=0));off+=size
