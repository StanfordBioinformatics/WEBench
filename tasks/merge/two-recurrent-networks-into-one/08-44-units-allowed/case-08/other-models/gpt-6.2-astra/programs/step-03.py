# WHY: Extract weight blocks by gate structure and analyze the constant-gate linearization as a state-space system.
import numpy as np
from pathlib import Path
s='''
import numpy as np
from scipy import linalg as la
def parts(W,j):
 d = {k: W[j+'_'+k] for k in ('W_ih','W_hh','b_ih','b_hh','V','c')}
 I,H,bi,bh,V,c=(d[k] for k in ('W_ih','W_hh','b_ih','b_hh','V','c'))
 I=I.reshape(3,64,8); H=H.reshape(3,64,64); bi=bi.reshape(3,64); bh=bh.reshape(3,64)
 dyn=np.nonzero(np.any(I[:2]!=0,axis=(0,2)) | np.any(H[:2]!=0,axis=(0,2)))[0]
 lin=np.setdiff1d(np.arange(64),dyn)
 sig=lambda v:(1+np.tanh(v/2))/2
 r,z=sig(bi[:2,lin]+bh[:2,lin])
 # linear part of constant-gate block, including (constant) affine input
 G=(1-z)[:,None]*r[:,None]*H[2,lin][:,lin]+np.diag(z)
 P=(1-z)[:,None]*np.column_stack((I[2,lin],bi[2,lin]+r*bh[2,lin]))
 Q=np.vstack((H[:,dyn][:,:,lin].reshape(-1,len(lin)),V[:,lin]))
 return locals()
'''
Path('/work/parts.py').write_text(s)
exec(s)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j in 'AB':
 p=parts(W,j)
 I,H,bi,bh,lin,dyn,r,z,G,P,Q=[p[t] for t in 'I H bi bh lin dyn r z G P Q'.split()]
 print(j,'dyn',dyn,'lin',lin)
 for a,x in [('Hll',H[:,lin][:,:,lin]),('Hld',H[:,lin][:,:,dyn]),('Hdd',H[:,dyn][:,:,dyn]),('Hdl',H[:,dyn][:,:,lin])]:
  print(a,x.shape,'frob',np.linalg.norm(x,axis=(1,2)),'nonzeros',np.sum(x!=0,axis=(1,2)))
 print('r, z range',r.min(),r.max(),z.min(),z.max())
 print('G eigs',np.sort_complex(np.linalg.eigvals(G)))
 print('G svs',np.linalg.svd(G,compute_uv=False))
 print('P svs',np.linalg.svd(P,compute_uv=False))
 print('Q svs',np.linalg.svd(Q,compute_uv=False))
