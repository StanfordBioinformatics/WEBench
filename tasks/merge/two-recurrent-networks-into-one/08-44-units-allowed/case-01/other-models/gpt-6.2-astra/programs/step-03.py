# WHY: Extract the constant-gate subsystem from the weights and characterize its linear realization without evaluating any input sequence.
import numpy as np
lib=r'''
import numpy as np
import scipy.linalg as la
def split(W,p):
 I=W[p+'_W_ih'].reshape(3,64,8)
 H=W[p+'_W_hh'].reshape(3,64,64)
 b=W[p+'_b_ih'].reshape(3,64)
 d=W[p+'_b_hh'].reshape(3,64)
 V=W[p+'_V']
 c=W[p+'_c']
 vary=(I[:2]!=0).any(axis=(0,2))|(H[:2]!=0).any(axis=(0,2))
 L=np.flatnonzero(~vary); N=np.flatnonzero(vary)
 # Constants specified by the gate biases; no input-dependent evaluations.
 r,z=(1+np.tanh((b[:2,L]+d[:2,L])/2))/2
 F=np.diag(z)+((1-z)*r)[:,None]*H[2][np.ix_(L,L)]
 U=(1-z)[:,None]*I[2,L]
 J=((1-z)*r)[:,None]*H[2][np.ix_(L,N)]
 e=(1-z)*(b[2,L]+r*d[2,L])
 G=np.column_stack((U,e,J))
 C=np.vstack([V[:,L],*(w[np.ix_(N,L)] for w in H)])
 return dict(I=I,H=H,b=b,d=d,V=V,c=c,L=L,N=N,F=F,U=U,J=J,e=e,G=G,C=C,r=r,z=z)
'''
open('/work/m.py','w').write(lib)
exec(lib)
np.set_printoptions(precision=4,suppress=True,linewidth=130)
for p in 'AB':
 a=split(W,p); globals().update(a)
 print('\n',p,'N',N)
 print('J nnz',np.count_nonzero(J))
 print('r,z ranges',r.min(),r.max(),z.min(),z.max())
 print('e inf-norm',np.max(abs(e)))
 print('F eigenvalues',np.sort_complex(la.eigvals(F)))
 for nam in ['F','G','C','U']:
  print(nam,'sv',la.svdvals(a[nam]))
 for k in [0,1,2]:
  print('N <- N norms',k,np.linalg.norm(H[k][np.ix_(N,N)],axis=1))
PY=None
