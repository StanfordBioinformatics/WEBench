# WHY: Construct a mechanistic low-rank fc1 drift estimate from label transfers and assess its magnitude; quantify candidate fc2 offsets using weight statistics.
exec(open('/work/an.py').read())
from pathlib import Path
Path('/work/model.py').write_text('''
from scipy.special import expit
src=np.r_[cat[1:],bul[1:]]; dst=np.repeat([0,11],3)
targets=np.array([0,11])
def z(X):
 return (X-X.mean(-1,keepdims=True))/X.std(-1,keepdims=True).clip(.0000001)
# Affinity projections on the unchanged trunk's main coefficient modes.
uc,sc,vc=la.svd(Z@Cn,full_matrices=False)
Xw=Z@ac@uc[:,:12]; Pu=Xw@la.pinv(Xw)
Kw=Z@(0.75*Cn@Cn.T+0.25*Dnorm@Dnorm.T)@Z
ks,ku=la.eigh(Kw)
Ks=(ku*(ks.clip(0)**.65))@ku.T
def chprof(Ba,Aa):
    T=(Ba-Ba.mean(0))@Z@Aa@Z@Ks
    T=z(T)
    # positive channel side of an edit: prefer channels with source-specific weight alignment
    F=np.exp(np.clip(.98*T,-3,2.5))
    F=F/F.mean(0,keepdims=True)
    return .18+.82*F/F.mean(1,keepdims=True)
def first_guess():
 B0=B.copy(); B0[src]+=.043; B0[targets]-=.032
 return B0
def aedit(B0):
 aff=.52*z(B0[src]-B0.mean(0))+.48*z((B0[src]-B0.mean(0))@Pu)
 df=B0[dst]-B0[src]
 # mix saturating estimates of contrast and source affinity
 L=(.35+1.30*expit(aff*1.5))*np.tanh((df+.008)/.14)
 L-=L.mean(1,keepdims=True)
 # Flat fc1 component along the contrast, shrinking the estimates within each group
 co=la.lstsq(L.T,A.mean(1)-A.mean())[0].reshape(2,3)
 co=.25*co + .75*co.mean(1,keepdims=True)
 co=co.ravel()
 P=chprof(B0,A)[src]
 delta=(L*co[:,None]).T@P
 return delta,L,co,P
''')
exec(Path('/work/model.py').read_text())
B0=first_guess(); d,L,co,P=aedit(B0); A0=A-d
print('coeffs',co,'p range',np.quantile(P,[0,.1,.5,.9,1]))
print('estimated drift stats',np.quantile(d,[0,.1,.5,.9,1]),d.std(), "avg col/row std",d.mean(0).std(),d.mean(1).std())
br=B0@Z
Gs=la.lstsq(br.T,Z@A0)[0]
print('after mean/SD of fc1 reg profiles',np.c_[Gs.mean(1),Gs.std(1)])
M=P-P.mean(1,keepdims=True)
print('channel-side correlations',np.round(rn(M)@rn(M).T,2))
# Residual magnitude of each destination after projection onto the other rows (including smoothed versions).
for g in groups:
 print("group",g)
 for i in g:
  O=br[g[g!=i]]
  vs=[]
  for x in [O,O@Pu,np.r_[O,O@Pu],br[np.arange(12)!=i]]:
   xr=la.orth(x.T); v=br[i]-br[i]@xr@xr.T
   vs.append([v.std(),np.std(v@Pu)])
  print(i,np.round(vs,3))
# Weight quantile comparison
for base in [B, B-B.mean(0,keepdims=True),B-.5*B.mean(0,keepdims=True)]:
 tq=.5*np.quantile(base,.8,axis=1)+.5*np.quantile(base,.92,axis=1)
 print("tail offsets",np.round(tq[una].mean()-tq,3))
