# WHY: Compute weight-derived linear-system spectra and controllability, without evaluating a network.
import numpy as np
import scipy.linalg as la
d=np.load('/work/sources.npz'); ix=np.load('/work/indices.npz')
np.set_printoptions(precision=9,suppress=True,linewidth=180)
out={}
for p in ['A','B']:
    l=ix[p+'_lin']; n=ix[p+'_non']
    wi=d[p+'_W_ih'].reshape(3,64,8); wh=d[p+'_W_hh'].reshape(3,64,64)
    bi=d[p+'_b_ih'].reshape(3,64); bh=d[p+'_b_hh'].reshape(3,64)
    r=(1+np.tanh((bi[0,l]+bh[0,l])/2))/2
    z=(1+np.tanh((bi[1,l]+bh[1,l])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(l,l)]
    U=(1-z)[:,None]*wi[2,l]
    b=(1-z)*(bi[2,l]+r*bh[2,l])
    O=np.concatenate([wh[:,n][:,:,l].reshape(-1,len(l)),d[p+'_V'][:,l]],axis=0)
    eig=la.eigvals(M)
    print('\n',p,'effective recurrence norm',la.norm(M),'spectral radius',max(abs(eig)))
    print('eigenvalues',eig[np.argsort(eig.real)])
    inputs=np.column_stack([U,b])
    ks=[inputs]
    for _ in range(64):
        ks.append(M@ks[-1])
    K=np.concatenate(ks,axis=1)
    print('controllability singular values',la.svdvals(K))
    gram=la.solve_discrete_lyapunov(M,inputs@inputs.T)
    ev=la.eigvalsh(gram)
    print('reachability gramian square-root eigenvalues',np.sqrt(np.maximum(ev[::-1],0)))
    og=la.solve_discrete_lyapunov(M.T,O.T@O)
    w,q=la.eigh(gram)
    L=q*np.sqrt(np.maximum(w,0))
    hsv=np.sqrt(np.maximum(la.eigvalsh(L.T@og@L),0))[::-1]
    print('Hankel singular values',hsv)
    print('non-non blocks norms',la.norm(wh[:,n][:,:,n],axis=(1,2)))
    for k,v in [('M',M),('U',U),('b',b),('O',O),('r',r),('z',z),('K',K)]:
        out[p+'_'+k]=v
np.savez('/work/linear_systems.npz',**out)
