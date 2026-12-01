# WHY: Compute algebraic reachability and observability spectra from subsystem weights, including the common input and constant bias direction.
import numpy as np
from scipy.linalg import block_diag
D=np.load('/work/sources.npz'); Ls=np.load('/work/linear_blocks.npz')
save={}
for p in ['A','B','joint']:
    if p!='joint':
        M=Ls[p+'_M']; J=np.column_stack([Ls[p+'_J'],Ls[p+'_q']])
        idx=Ls[p+'_L']; nidx=Ls[p+'_N']
        C=np.vstack([D[p+'_V'][:,idx],D[p+'_W_hh'].reshape(3,64,64)[:,nidx][:,:,idx].reshape(-1,49)])
    else:
        M=block_diag(Ls['A_M'],Ls['B_M'])
        J=np.vstack([np.column_stack([Ls[j+'_J'],Ls[j+'_q']]) for j in ['A','B']])
        C=block_diag(save['A_C'],save['B_C'])
    R=[]; P=J.copy()
    for k in range(128):
        R.append(P); P=M@P
    R=np.concatenate(R,axis=1)
    u,s,vt=np.linalg.svd(R,full_matrices=False)
    print('\n',p,'reachability SV:\n',s)
    print('relative tail',[(k,float(np.linalg.norm(s[k:])/np.linalg.norm(s))) for k in [8,12,15,16,20,24,30,36,42,48] if k<len(s)])
    O=[]; P=C.copy()
    for k in range(128):
        O.append(P);P=P@M
    so=np.linalg.svd(np.vstack(O),compute_uv=False)
    print('observability SV:\n',so)
    print('invariance residuals',[(k,float(np.linalg.norm(M@u[:,:k]-u[:,:k]@(u[:,:k].T@M@u[:,:k])))) for k in [15,20,30,42] if k<len(s)])
    for name,a in [('M',M),('J',J),('C',C),('Q',u),('s',s)]:
        save[p+'_'+name]=a
np.savez('/work/subspace_analysis.npz',**save)
