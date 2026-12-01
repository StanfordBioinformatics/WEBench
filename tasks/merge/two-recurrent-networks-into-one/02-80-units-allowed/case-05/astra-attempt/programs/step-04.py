# WHY: Compute algebraic reachability and observability Gramians from linearized weight matrices, without evaluating any input sequence.
import numpy as np, scipy.linalg as la
D=np.load('/work/linear_analysis.npz'); out={}
np.set_printoptions(precision=9,suppress=True,linewidth=160)
M=la.block_diag(D['A_M'],D['B_M'])
N=np.concatenate([D['A_N'],D['B_N']],axis=0)
b=np.r_[D['A_b'],D['B_b']]
C=la.block_diag(D['A_C'],D['B_C'])
G=np.column_stack([N,b])
for label,m,g,c in [('A',D['A_M'],np.column_stack([D['A_N'],D['A_b']]),D['A_C']),
                     ('B',D['B_M'],np.column_stack([D['B_N'],D['B_b']]),D['B_C']),
                     ('joint',M,G,C)]:
    P=la.solve_discrete_lyapunov(m,g@g.T)
    Q=la.solve_discrete_lyapunov(m.T,c.T@c)
    ep,U=la.eigh((P+P.T)/2); ep=ep[::-1]; U=U[:,::-1]
    print(label,'reachability square roots',np.sqrt(np.maximum(ep,0)))
    R=U*np.sqrt(np.maximum(ep,0))
    hs=np.sqrt(np.maximum(la.eigvalsh(R.T@Q@R),0))[::-1]
    print(label,'Hankel singular values',hs)
    blocks=[g]
    for i in range(127): blocks.append(m@blocks[-1])
    s=la.svdvals(np.concatenate(blocks,axis=1))
    print(label,'reachability singular values (128 powers)',s)
    out[label+'_P']=P; out[label+'_Q']=Q
np.savez('/work/gramians.npz',M=M,G=G,C=C,**out)
