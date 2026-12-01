# WHY: Compare mechanistic templates by their alignment with fc1 weight residuals not used to define the channel axes.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=160)
M,P=build(base_a=.014,select_a=.017)
Am=(M[:,:128]+A0)/2; Bm=(P[:,:128]+B0)/2
X=centered(Bm);X-=X.mean(1,keepdims=True)
l,w=np.linalg.eigh(X@X.T); pc=(w*(.6+np.maximum(l,0))**-.56)@w.T
pr=uc[:,:12]@uc[:,:12].T; F=E-pr
zs=st(pc@X@centered(Am)@pr); v=.12+np.logaddexp(0,1.8*zs-.25);v/=v.mean(1,keepdims=True)
zo=conn(Am,Bm)[1]; H=affinities(Am,Bm)[1]; D=Bm[src]-Bm[dest]
tar=(-A0@F).ravel()
def stats(h,v,noise=.55,expr='base'):
 S=(h[src]*D).T@v[src];N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
 if expr=='base':R=S/np.sqrt(S*S+noise*N+.008**2)
 elif expr=='linear':
  R=S/np.sqrt(np.mean(S*S+noise*N))
 elif expr=='pergroup':
  R=0
  for i in targets:
   take=dest==i; ds=D[take]; hs=h[src[take]]; vs=v[src[take]]
   s=(hs*ds).T@vs;n=(hs*(ds**2+.016**2)).T@(vs**2)
   R+=s/np.sqrt(s*s+noise*n+.008**2)/np.sqrt(2)
 else:
  R=((h[src]*np.tanh(D/.08)).T@v[src])/np.sqrt(3)
 m=R.mean(1,keepdims=True)*np.ones((1,128))
 xx=np.stack([(x@F).ravel() for x in (m,R-m)],1)
 co=np.linalg.lstsq(xx,tar,rcond=None)[0]; fit=xx@co
 return np.r_[co,np.linalg.norm(fit),np.std(co[0]*m),np.std(co[1]*(R-m))]
print("co common/selective, norm of residual explained, implied RMS common/selective shift")
for nm,h in [('no h gate',H*0+.5),('gate',H),('gate without row mean',expit(1.75*(zo-.18))),('weak gate',.3+.5*H),('hard gate',H**2),('gate only row common',H*0+expit(1.5*st(Am.mean(1))))]:
 print(nm,stats(h,v))
for p in [.4,.7,1.,1.5,2.5,4.]:
 print('v power',p,stats(H,v**p/(v**p).mean(1,keepdims=True)))
for e in ['linear','pergroup','sum']:
 print(e,stats(H,v,expr=e))
for ratio in [0,.25,.65,1,1.5]:
 D0=D.copy();D=(B0+ratio*(P[:,:128]-B0))[src]-(B0+ratio*(P[:,:128]-B0))[dest]
 print('B timing',ratio,stats(H,v))
 D=D0
