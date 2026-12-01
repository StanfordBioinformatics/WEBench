# WHY: Contrast true-vs-placebo update directions in fc1, using only weights and permutations of the stated merger groups.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
M,P=build()
Am=.5*(M[:,:128]+A0); Bm=.5*(P[:,:128]+B0)
X=centered(Bm); X-=X.mean(1,keepdims=True)
L,V=np.linalg.eigh(X@X.T); pr=(V*(.6+np.maximum(0,L))**-.56)@V.T
aff=affinities(Am,Bm)[1]
for r in [9,14,24]:
 proj=uc[:,:r]@uc[:,:r].T;perp=E-proj
 vi=st(pr@X@centered(Am)@proj)
 v=.12+np.logaddexp(0,1.8*vi-.25);v/=v.mean(1,keepdims=True)
 g1,g2=[np.r_[t,ss] for t,ss in zip(targets,Gs)]
 def rr(ts):
  ss=np.r_[g1[g1!=ts[0]],g2[g2!=ts[1]]];tt=np.repeat(ts,3)
  D=Bm[ss]-Bm[tt]
  S=(aff[ss]*D).T@v[ss];N=(aff[ss]*(D**2+.016**2)).T@(v[ss]**2)
  R=S/np.sqrt(S*S+.55*N+.008**2)
  m=R.mean(1,keepdims=True)*np.ones((1,128))
  return np.stack([m,R-m],axis=-1)
 Q=np.stack([rr([i,j]) for i in g1 for j in g2]) # template x row x col x component
 def hp(X):
  return np.stack([(X[:,:,k]@perp).ravel() for k in range(X.shape[-1])],-1)
 Z=hp(Q[0]); T=hp(Q.mean(0))
 tar=(-A0@perp).ravel()
 print("r",r,"alpha with group-exchangeable template as nuisance",np.linalg.lstsq(np.c_[Z,T],tar,rcond=None)[0])
 if r==14:
  print('individual fit coeff common/selective: rows choose recipient in group1, cols in group2')
  for f in Q.reshape(4,4,128,128,2):
   print(np.array([np.linalg.lstsq(hp(ff),tar,rcond=None)[0] for ff in f]))
 # a generic supervised-training alignment control
 ds=X-X.mean(0)
 S=(aff*ds).T@v; N=(aff*ds**2).T@(v**2)
 H=S/np.sqrt(S*S+.55*N+.008**2)
 hh=H.mean(1,keepdims=True)*np.ones((1,128))
 print('coeffs: real common/selective, symmetric common/selective, generic common/selective')
 print(np.linalg.lstsq(np.c_[Z,T,hp(np.stack([hh,H-hh],axis=-1))],tar,rcond=None)[0])
