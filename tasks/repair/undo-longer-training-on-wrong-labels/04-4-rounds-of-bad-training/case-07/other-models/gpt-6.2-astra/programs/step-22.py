# WHY: Compare frozen channel subspaces and drift estimates obtained with the last convolution alone versus both adjacent convolutions.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=150)
C5=W['conv5_w'].reshape(128,-1); C6=C.reshape(128,128,7)
# eff path gram of conv6 rows, retaining vertical kernel offsets
D=C5/np.linalg.norm(C5,axis=1,keepdims=True)**.5
K5=D@D.T
K6=sum(C6[:,:,j]@K5@C6[:,:,j].T for j in range(7))
K6m=C6.mean(2)@K5@C6.mean(2).T
u2=np.linalg.eigh(K6)[1][:,::-1]; u3=np.linalg.eigh(K6m)[1][:,::-1]
M,P=build(base_a=.014,select_a=.017)
Am=(M[:,:128]+A0)/2; Bm=(P[:,:128]+B0)/2
X=centered(Bm);X-=X.mean(1,keepdims=True)
l,w=np.linalg.eigh(X@X.T);pc=(w*(.6+np.maximum(l,0))**-.56)@w.T
h=affinities(Am,Bm)[1];D=Bm[src]-Bm[dest]
for title,u in [('conv6',uc),('conv5-6',u2),('pooled conv5-6',u3)]:
 pr=u[:,:12]@u[:,:12].T; F=E-pr
 print(title,'overlap C modes with subspace',np.sum((uc[:,:12].T@u[:,:12])**2,axis=1))
 vi=st(pc@X@centered(Am)@pr)
 v=.12+np.logaddexp(0,1.8*vi-.25); v/=v.mean(1,keepdims=True)
 S=(h[src]*D).T@v[src]; N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
 R=S/np.sqrt(S*S+.55*N+.008**2)
 m=R.mean(1,keepdims=True)*np.ones((1,128))
 xx=np.stack([(x@F).ravel() for x in (m,R-m)],1)
 print('common/selective inverse drift estimates',np.linalg.lstsq(xx,(-A0@F).ravel(),rcond=None)[0])
