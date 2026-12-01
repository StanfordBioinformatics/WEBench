# WHY: Partition by constant gates and extract small-signal state-space matrices directly from weights.
import numpy as np
code=r'''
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
'''
open('/work/parts.py','w').write(code)
exec(code)
np.set_printoptions(precision=5,suppress=True,linewidth=145)
for s in 'AB':
 d=parts(W,s); globals().update(d)
 print(s,'const',l,'nonlinear',m,'q',q)
 for name,a in [('I_n const',I[2,p]),('H_n pp',H[2,p][:,p]),('H_n pq',H[2,p][:,q]),('V_q',V[:,q]),('V_p',V[:,p]),('I_q',I[:,q].reshape(3*m,8)),('H_qq',H[:,q][:,:,q].reshape(-1,m)),('H_qp',C[:-4]),('F',F),('G_in',G[:,:8]),('G_q',G[:,8:-1]),('G_c',G[:,-1:])]:
  print(name,'maxabs',np.abs(a).max(),'zero.frac',np.mean(a==0),'sv',np.linalg.svd(a,compute_uv=False))
 print("eig F",np.sort_complex(np.linalg.eigvals(F)))
