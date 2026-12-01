# WHY: Estimate whether the two merger groups, or particular source breeds, left different drift magnitudes in fc1.
exec(open('/work/repair.py').read())
M,P=build(base_a=.0145,select_a=.019); Am=(A0+M[:,:128])/2;Bm=(B0+P[:,:128])/2
X=centered(Bm); X-=X.mean(1,keepdims=True)
l,w=np.linalg.eigh(X@X.T);pc=(w*(.6+np.maximum(l,0))**-.56)@w.T
h=affinities(Am,Bm)[1];D=Bm[src]-Bm[dest]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for r in [6,9,12,16,24]:
 pr=uc[:,:r]@uc[:,:r].T; F=E-pr
 vi=st(pc@X@centered(Am)@pr)
 v=.12+np.logaddexp(0,1.8*vi-.25); v/=v.mean(1,keepdims=True)
 SS=(h[src]*D)[:,:,None]*v[src,None,:]
 S=SS.sum(0);N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
 Rs=SS/np.sqrt(S*S+.55*N+.008**2)[None,:,:]
 def estimate(Q):
  m=Q.mean(2,keepdims=True)*np.ones((1,1,128));xx=np.r_[m,Q-m]@F
  xx=xx.reshape(xx.shape[0],-1).T
  co=np.linalg.lstsq(xx,(-A0@F).ravel(),rcond=None)[0]
  se=np.sqrt(np.diag(np.linalg.inv(xx.T@xx)))*.052
  return co,se
 cg,sg=estimate(np.stack([Rs[dest==t].sum(0) for t in targets]))
 cc,sc=estimate(Rs)
 print('r',r,'group common+inter',cg,'se',sg)
 print('source common+inter',cc,'se',sc)
