
def effdc(W,i):
 k=W['conv%d_w'%i]
 sizes=[0,64,32,16,8,8,8]
 N=sizes[i];s=2 if i<=2 else 1
 d=2 if i==3 else 1
 def valid(k):
  coords=np.arange((N+s-1)//s)[:,None]*s+np.arange(k)*d-k//2*d
  return ((coords>=0)&(coords<N)).mean(0)
 m=np.einsum('ocij,i,j->oc',k,valid(k.shape[-2]),valid(k.shape[-1]))
 if i==4:
  y=np.zeros((96,96))
  for g in range(4):y[g*24:g*24+24,g*24:g*24+24]=m[g*24:g*24+24]
  m=y
 return m
def estmean(W,i,prior,ridge=.4):
 D=effdc(W,i)
 b=W['conv%d_b'%i]
 p=np.broadcast_to(prior,(D.shape[1],))
 R=np.linalg.solve(D.T@D+ridge**2*np.eye(len(p)),D.T@(-b-D@p))
 return p+R,b+D@(p+R)
