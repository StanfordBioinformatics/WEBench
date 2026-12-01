
from stats import *
from scipy.linalg import cholesky,svd
def row_weights(ab,wr=.2,wz=.2,wn=.5):
 return np.concatenate([np.repeat([wr,wz,wn,1.],[d['m']]*3+[4]) for d in ab])
def bal(f,P,c,k):
 L=cholesky(P,lower=True)
 O=lyap(f.T,c.T@c)
 R=cholesky((O+O.T)/2,lower=False)
 _,s,vt=svd(R@L,full_matrices=False)
 T=L@vt[:k].T/np.sqrt(s[:k])
 Ti=(vt[:k]@np.linalg.inv(L))*np.sqrt(s[:k,None])
 return T,Ti,s
def gram_loss(f,g,c,fr,gr,cr,ab):
 ff=block_diag(f,fr); gg=np.vstack((g,gr))
 cc=np.hstack((c,-cr))
 K=gram(ff,gg); K0=K[:len(f),:len(f)]
 cov=cc@K@cc.T
 var=c@K0@c.T
 index=[]; off=0
 for d in ab:
  m=d['m']
  for l in [m,m,m,4]:
   index.append(slice(off,off+l)); off+=l
 def stds(M):
  return np.sqrt([M.diagonal()[i].sum().clip(0) for i in index])
 return stds(cov),stds(var)
