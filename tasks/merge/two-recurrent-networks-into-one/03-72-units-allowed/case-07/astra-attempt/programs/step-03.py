# WHY: Derive constant-gate linear operators from weights and inspect their spectra and reachability.
import numpy as np
import scipy.linalg as la
D=np.load('/work/sources.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=180)
save={}
for s in ['A','B']:
    I=D[s+'_W_ih'].reshape(3,64,8); R=D[s+'_W_hh'].reshape(3,64,64)
    bi=D[s+'_b_ih'].reshape(3,64); bh=D[s+'_b_hh'].reshape(3,64)
    lin=np.where(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([R[g][np.ix_(non,lin)] for g in range(3)]+[D[s+'_V'][:,lin]])
    print('\n',s,'linear count',len(lin),'nonlinear count',len(non))
    print('linear W_hn norm',la.norm(R[2][np.ix_(lin,lin)]),'F norm',la.norm(F),'G norm',la.norm(G),'d norm',la.norm(d))
    vals,T=la.eig(F)
    order=np.lexsort((vals.imag, vals.real))
    print('F eigenvalues',vals[order])
    print('eigenvector cond',np.linalg.cond(T))
    print('F singular values',la.svdvals(F))
    # This is a Gramian computed only from weight-derived linear operators, not a network run.
    U=np.column_stack([G,d])
    P=la.solve_discrete_lyapunov(F,U@U.T)
    print('reachability Gramian eigenvalues',la.eigvalsh(P)[::-1])
    print('d max',abs(d).max(),'steady offset norm',la.norm(la.solve(np.eye(len(lin))-F,d)))
    print('rowwise abs bound spectral radius',max(abs(la.eigvals(abs(F)))))
    for name,v in [('lin',lin),('non',non),('r',r),('z',z),('F',F),('G',G),('d',d),('C',C)]:
        save[s+'_'+name]=v
np.savez('/work/linear_parts.npz',**save)
