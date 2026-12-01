# WHY: Cross-check the shared readout correction against its effect on the signed first-layer drift measurement.
exec(open('/work/repair.py').read())
M,P=refined();_,Q=finalbuild()
Am=(A0+M[:,:128])/2;Bm=(B0+P[:,:128])/2
J=Q[:,:128]-P[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=145)
for r in [9,14,24]:
 pr=uc[:,:r]@uc[:,:r].T; F=E-pr
 X=centered(Bm);X-=X.mean(1,keepdims=True)
 l,w=np.linalg.eigh(X@X.T);pc=(w*(.6+np.maximum(l,0))**-.56)@w.T
 vi=st(pc@X@centered(Am)@pr)
 v=.12+np.logaddexp(0,1.8*vi-.25);v/=v.mean(1,keepdims=True)
 h=affinities(Am,Bm)[1]
 print('r',r)
 for k in [0,.5,1.,-.5]:
  Bm1=Bm+k*J;D=Bm1[src]-Bm1[dest]
  SS=(h[src]*D)[:,:,None]*v[src,None,:]
  S=SS.sum(0);N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
  RR=SS/np.sqrt(S*S+.55*N+.008**2)
  R=np.stack([RR[dest==t].sum(0) for t in targets]); rm=R.mean(2,keepdims=True)*np.ones((1,1,128))
  xx=(np.r_[rm,R-rm]@F).reshape(4,-1).T
  co=np.linalg.lstsq(xx,(-A0@F).ravel(),rcond=None)[0]
  print(k,'explained residual norm',round(np.linalg.norm(xx@co),4),'scales',co)
