# WHY: Analyze the joint linear operators and weight-derived reduction errors,
# including a stationary input covariance calculated from the public input law.
import numpy as np
import scipy.linalg as la
D=np.load('/work/linear_blocks.npz')
L=la.block_diag(D['A_L'],D['B_L'])
G=np.vstack([D['A_G'],D['B_G']])
d=np.concatenate([D['A_d'],D['B_d']])
C=la.block_diag(D['A_C'],D['B_C'])
U=np.column_stack([G,d])
P=la.solve_discrete_lyapunov(L,U@U.T)
Q=la.solve_discrete_lyapunov(L.T,C.T@C)
ep,up=la.eigh(P);eq,uq=la.eigh(Q)
fp=up*np.sqrt(np.maximum(ep,0));fq=uq*np.sqrt(np.maximum(eq,0))
hsv=la.svdvals(fq.T@fp)
np.set_printoptions(precision=10,suppress=True,linewidth=160)
print('Joint controllability eigenvalues',ep[::-1])
print('Joint Hankel singular values',hsv)
T=up[:,-16:]
print('16D invariance residual',la.norm(L@T-T@(T.T@L@T)))
print('16D input residual',la.norm(U-T@(T.T@U)))
# Exact stationary marginal covariance: pulses occupy 2/(23+2) of steps.
varctrl=np.mean((np.arange(-64,65)/64)**2)
varnoise=np.mean([np.mean((np.arange(-a,a+1)/64)**2) for a in range(16,65)])
varpulse=(2/25)*np.mean((np.arange(32,65)/64)**2)
cov=np.diag([varctrl]*3+[varnoise]*3+[varpulse,0.75*varpulse])
cov[6,7]=cov[7,6]=0.25*varpulse
print('Input covariance',cov)
print('Core signature nearest distances')
W=np.load('/work/sources.npz')
f=[]
for p in ['A','B']:
    core=np.load('/work/structure_'+p+'.npz')['core']
    wi=W[p+'_W_ih'].reshape(3,64,8)
    bi=(W[p+'_b_ih']+W[p+'_b_hh']).reshape(3,64)
    f.append(np.hstack([wi[g,core] for g in range(3)]+[bi[:2,core].T]))
print(np.min(la.norm(f[0][:,None]-f[1][None,:],axis=2),axis=1))
np.savez('/work/joint_linear.npz',L=L,G=G,d=d,C=C,cov=cov,T16=T)
