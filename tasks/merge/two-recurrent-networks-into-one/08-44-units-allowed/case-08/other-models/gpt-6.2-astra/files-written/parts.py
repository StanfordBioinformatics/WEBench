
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
