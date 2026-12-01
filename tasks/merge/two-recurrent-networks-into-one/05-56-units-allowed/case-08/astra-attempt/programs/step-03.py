# WHY: Derive autonomous small-signal systems and inspect their weight-derived spectra and Gramians.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load('/work/sources.npz'); save={}
np.set_printoptions(precision=7,suppress=True,linewidth=140)
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8); wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    s=np.where(np.linalg.norm(wi,axis=(0,2))<.1)[0]; q=np.setdiff1d(np.arange(64),s)
    r=(1+np.tanh((bi[0,s]+bh[0,s])/2))/2
    z=(1+np.tanh((bi[1,s]+bh[1,s])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(s,s)]
    U=(1-z)[:,None]*wi[2,s]
    b=(1-z)*(bi[2,s]+r*bh[2,s])
    C=np.vstack([wh[:,q,:].reshape(-1,64)[:,s],D[p+'_V'][:,s]])
    print('\n',p,'gate r',r.min(),r.max(),'z',z.min(),z.max(),'b norm',np.linalg.norm(b))
    eig=np.linalg.eigvals(L)
    print('eigenvalues',eig[np.argsort(abs(eig))[::-1]])
    K=np.column_stack([U,b]); parts=[]
    for i in range(100):
        parts.append(K); K=L@K
    print('reachability svals',np.linalg.svd(np.column_stack(parts),compute_uv=False))
    P=solve_discrete_lyapunov(L,np.column_stack([U,b])@np.column_stack([U,b]).T)
    Q=solve_discrete_lyapunov(L.T,C.T@C)
    ep, vp=np.linalg.eigh((P+P.T)/2); R=vp*np.sqrt(np.maximum(ep,0))[None,:]
    print('Hankel svals',np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1])
    for k,a in [('L',L),('U',U),('b',b),('C',C),('small',s),('nonlinear',q),('r',r),('z',z)]:
        save[p+'_'+k]=a
np.savez('/work/linear.npz',**save)
