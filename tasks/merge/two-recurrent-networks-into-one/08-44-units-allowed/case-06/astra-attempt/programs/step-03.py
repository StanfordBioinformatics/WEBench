# WHY: Derive constant-gate linear operators from weights and inspect their spectra
# and controllability/observability Gramians; no input sequence is evaluated.
import numpy as np
import scipy.linalg as la
W=np.load('/work/sources.npz')
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for p in ['A','B']:
    s=np.load('/work/structure_'+p+'.npz')
    core,rest=s['core'],s['rest']
    wi=W[p+'_W_ih'].reshape(3,64,8)
    wh=W[p+'_W_hh'].reshape(3,64,64)
    bi=W[p+'_b_ih'].reshape(3,64)
    bh=W[p+'_b_hh'].reshape(3,64)
    r=(1+np.tanh((bi[0,rest]+bh[0,rest])/2))/2
    z=(1+np.tanh((bi[1,rest]+bh[1,rest])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(rest,rest)]
    G=(1-z)[:,None]*wi[2,rest]
    d=(1-z)*(bi[2,rest]+r*bh[2,rest])
    C=np.concatenate([wh[g][np.ix_(core,rest)] for g in range(3)]+[W[p+'_V'][:,rest]])
    D=np.column_stack([G,d])
    ev=la.eigvals(L)
    print('\n',p,'L eigenvalues',ev[np.argsort(-abs(ev))])
    print('L singulars',la.svdvals(L))
    print('G singulars',la.svdvals(G),'d norm',la.norm(d))
    P=la.solve_discrete_lyapunov(L,D@D.T)
    Q=la.solve_discrete_lyapunov(L.T,C.T@C)
    ep,up=la.eigh(P); eq,uq=la.eigh(Q)
    fp=up*np.sqrt(np.maximum(ep,0))
    fq=uq*np.sqrt(np.maximum(eq,0))
    hsv=la.svdvals(fq.T@fp)
    print('P eigenvalues',ep[::-1])
    print('Hankel singular values',hsv)
    for name,a in [('L',L),('G',G),('d',d),('C',C),('r',r),('z',z)]:
        out[p+'_'+name]=a
np.savez('/work/linear_blocks.npz',**out)
a=out['A_L'];b=out['B_L']
ea=la.eigvals(a);eb=la.eigvals(b)
print('\nCross-source nearest eigenvalue distances',np.sort(np.min(abs(ea[:,None]-eb[None,:]),axis=1)))
L=la.block_diag(a,b)
D=np.row_stack([np.column_stack([out[p+'_G'],out[p+'_d']]) for p in ['A','B']])
C=la.block_diag(out['A_C'],out['B_C'])
P=la.solve_discrete_lyapunov(L,D@D.T)
Q=la.solve_discrete_lyapunov(L.T,C.T@C)
ep,up=la.eigh(P);eq,uq=la.eigh(Q)
fp=up*np.sqrt(np.maximum(ep,0));fq=uq*np.sqrt(np.maximum(eq,0))
print('Joint Hankel singular values',la.svdvals(fq.T@fp))
