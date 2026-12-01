
import numpy as np
from scipy.linalg import block_diag
def parts(W,s):
 I=W[s+'_W_ih'].reshape(3,64,8); H=W[s+'_W_hh'].reshape(3,64,64)
 bi=W[s+'_b_ih'].reshape(3,64); bh=W[s+'_b_hh'].reshape(3,64)
 V=W[s+'_V']; c=W[s+'_c']
 const=~((I[:2]!=0).any(axis=(0,2)) | (H[:2]!=0).any(axis=(0,2)))
 p=np.where(const)[0]; q=np.where(~const)[0]; l=len(p); m=len(q)
 sig=lambda u: (1+np.tanh(0.5*u))/2
 r,z=sig((bi+bh)[:2,p])
 # preactivation of const units is D*x + rH*hidden + b
 J=(1-z)*r
 F=np.diag(z)+J[:,None]*H[2,p][:,p]
 G=np.hstack(((1-z)[:,None]*I[2,p], J[:,None]*H[2,p][:,q], ((1-z)*(bi[2,p]+r*bh[2,p]))[:,None]))
 C=np.vstack((H[:,q][:,:,p].reshape(-1,l),V[:,p]))
 return dict(I=I,H=H,bi=bi,bh=bh,V=V,c=c,p=p,q=q,l=l,m=m,r=r,z=z,F=F,G=G,C=C)
