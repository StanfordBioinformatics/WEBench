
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
