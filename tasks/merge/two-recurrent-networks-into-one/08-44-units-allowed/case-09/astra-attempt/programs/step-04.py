# WHY: Analyze the joint weight-derived linear realization and input-law covariance; no sequence or network is evaluated.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, svdvals
D=np.load('/work/sources.npz'); L=np.load('/work/linear_analysis.npz')
np.set_printoptions(precision=8,suppress=True,linewidth=180)
M=block_diag(L['A_M'],L['B_M'])
N=np.vstack([L['A_N'],L['B_N']]); d=np.r_[L['A_d'],L['B_d']]
C=block_diag(L['A_C'],L['B_C'])
P=solve_discrete_lyapunov(M,N@N.T+np.outer(d,d))
ev,U=np.linalg.eigh((P+P.T)/2); U=U[:,np.argsort(ev)[::-1][:16]]
print('joint P eigenvalues',np.sort(ev)[::-1][:25])
print('invariant residual',np.linalg.norm(M@U-U@(U.T@M@U)))
print('input residual',np.linalg.norm(N-U@(U.T@N)),'bias residual',np.linalg.norm(d-U@(U.T@d)))
m=U.T@M@U; n=U.T@N; b=U.T@d; c=C@U
print('joint mode eigenvalues',np.sort_complex(np.linalg.eigvals(m)))
for p in ['A','B']:
    core=L[p+'_core']
    R=D[p+'_W_hh'].reshape(3,64,64)
    print(p,'core recurrence singular values',*[svdvals(R[g][np.ix_(core,core)]) for g in range(3)])
    print(p,'core output singular values',svdvals(D[p+'_V'][:,core]))
    print(p,'linear output projection norm',np.linalg.norm(D[p+'_V'][:,L[p+'_lin']]@U[:48 if p=='A' else 50]) if False else '')
# Stationary autocovariances calculated directly from the stated renewal/pulse law.
cov=np.zeros((49,8,8))
var_control=np.mean((np.arange(-64,65)/64)**2)
var_noise=np.mean(np.arange(16,65)*(np.arange(16,65)+1)/(3*64**2))
var_pulse=np.mean((np.arange(32,65)/64)**2)
for lag in range(49):
    cov[lag,:3,:3]=np.eye(3)*var_control*np.mean(np.maximum(np.arange(8,49)-lag,0))/28
    if lag==0: cov[lag,3:6,3:6]=np.eye(3)*var_noise
    pulse_factor=np.mean(np.maximum(np.arange(1,4)-lag,0))/25
    cov[lag,6:8,6:8]=pulse_factor*var_pulse*np.array([[1,.25],[.25,.75]])
S=n@cov[0]@n.T
mp=np.eye(16)
for lag in range(1,49):
    mp=mp@m
    tmp=mp@n@cov[lag]@n.T
    S+=tmp+tmp.T
Pc=solve_discrete_lyapunov(m,S)
# Treat constant-bias direction as a highly correlated algebraic forcing for reduction prioritization.
rho=.99
Db=np.linalg.solve(np.eye(16)-rho*m,b)
Sb=np.outer(b,b)+rho*(np.outer(m@Db,b)+np.outer(b,m@Db))
Pb=solve_discrete_lyapunov(m,Sb)
for name,pp in [('white',U.T@P@U),('colored',Pc),('colored+bias',Pc+Pb)]:
    e,u=np.linalg.eigh((pp+pp.T)/2); root=u*np.sqrt(np.maximum(e,0))
    q=solve_discrete_lyapunov(m.T,c.T@c)
    print(name,'Hankel singular values',np.sqrt(np.maximum(np.linalg.eigvalsh(root.T@q@root),0))[::-1])
np.savez('/work/joint.npz',M=M,N=N,d=d,C=C,U=U,m=m,n=n,b=b,c=c,Pwhite=U.T@P@U,Pcolor=Pc,Pbias=Pb,cov=cov)
