# WHY: Estimate drift coefficients from disjoint filter-frequency components and measure remaining readout-correlated directions.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=160)
M,P=build()
A=M[:,:128]; B=P[:,:128]; Am=(A0+A)*.5; Bm=(B0+B)*.5
def template_smooth(r=14,temp=1.8,noise=.55):
 p=uc[:,:r]@uc[:,:r].T
 X=centered(Bm); X=X-X.mean(1,keepdims=True)
 L,V=np.linalg.eigh(X@X.T)
 partial=(V*(.6+np.maximum(0,L))**-.56)@V.T
 vi=st((partial@X)@centered(Am)@p)
 v=.12+np.logaddexp(0,temp*vi-.25); v/=v.mean(1,keepdims=True)
 h=affinities(Am,Bm)[1]
 D=Bm[src]-Bm[dest]
 S=(h[src]*D).T@v[src]
 N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
 R=S/np.sqrt(S*S+noise*N+.008**2)
 return R
for r in [6,9,12,16,24]:
 R=template_smooth(r); u=uc[:,:r]
 ph=E-u@u.T
 X=R.mean(1,keepdims=True)*np.ones((1,128)); Y=R-X
 xx=np.stack([(x@ph).ravel() for x in (X,Y)],1)
 print('r',r,'coeffs',np.linalg.lstsq(xx,(-A0@ph).ravel(),rcond=None)[0],
 'std errors', np.sqrt(np.diag(np.linalg.inv(xx.T@xx)))*.052)
r=14;Q=E-uc[:,:r]@uc[:,:r].T
fac=Q@Ec
for title,F in [('original',A0),('provisional',A)]:
 print(title,'residual common corr Bhat')
 z=F@fac
 print(np.corrcoef(z,B)[0,1:])
 print('sd residual with eperp',z.std(), 'resid normalized magnitude',z.std()/np.linalg.norm(fac))
print('per-unit residual shift proxy stats conditioned on inverse-template mean')
R=template_smooth(r); x=R.mean(1)
for js in np.array_split(np.argsort(x),8):
 print(round(x[js].mean(),2),np.round([(F[js]@fac).mean()/(np.linalg.norm(fac)**2*np.sqrt(128)) for F in [A0,A]],3))
