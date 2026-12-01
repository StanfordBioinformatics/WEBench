# WHY: Compare analytically defined repairs using weight-Gram agreement only, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
K=W["conv6_w"].reshape(128,-1)
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
G=Kn@Kn.T
groups=[[0,7,10,5],[2,3,11,8],[1,4,9,6]]
d=np.array([g[:3] for g in groups]).ravel(); t=np.array([g[3] for g in groups])
dm=B[d].mean(0); tm=B[t].mean(0); q=tm-dm
C=B.copy(); C[d]-=dm; C[t]-=tm
P=np.linalg.pinv(C)@C
r=A.mean(1); rN=r-P@r
e=np.ones(128)
tmr=tm-r*(tm@r)/(r@r)
qr=q-r*(q@r)/(r@r)
# Project away the shared outgoing gauge and incoming constant-weight directions.
N=np.array([B.mean(0),r]).T
qnr=q-N@np.linalg.lstsq(N,q,rcond=None)[0]
off=~np.eye(128,dtype=bool)
def corr(X,Y):
    return np.corrcoef(X[off],Y[off])[0,1]
def cosgram(M):
    Q=M.T@M
    z=np.sqrt(np.diag(Q))
    return Q/z[:,None]/z[None,:]
print("fc1 correction: alpha, trunk correlation with raw/normalized fc1 column Gram")
for kind,v in [("full-rowmean",r),("outside-class-space",rN)]:
    for alpha in [0,.25,.5,.75,1,1.25]:
        AA=A-alpha*np.outer(v,e)
        print(kind,alpha,corr(AA.T@AA,G),corr(cosgram(AA),G))
H=A-np.outer(r,e)
HH=H@H.T
hvals,hvecs=np.linalg.eigh(HH)
order=np.argsort(hvals)[::-1]; hvals=hvals[order]; hvecs=hvecs[:,order]
print("mean-removed incoming Gram eigenvalues",hvals[:20])
y=np.full(12,-.25); y[t]=.75
qs={"zero":np.zeros(128),"target-residual":(4/3)*tmr,
    "q-remove-gauge-and-inputmean":qnr,
    "q-remove-inputmean":qr,"original":q}
for n in [8,12,16,24]:
    pp=hvecs[:,:n]@hvecs[:,:n].T
    qs["projected-q-"+str(n)]=pp@qnr
for key,z in qs.items():
    CC=C+np.outer(y,z)
    print("fc2",key,"qnorm",np.linalg.norm(z),
          "gram-corr-to-mean-removed-fc1",corr(CC.T@CC,HH),
          "q-incoming-gain",np.linalg.norm(z@H)/(np.linalg.norm(z)+1e-12),
          "q-class-space-fraction",np.linalg.norm(P@z)/(np.linalg.norm(z)+1e-12))
# Missing-contrast covariance residual in the known class-contrast nullspace.
PN=np.eye(128)-P
NHH=PN@HH@PN
nv,nu=np.linalg.eigh(NHH)
ii=np.argsort(nv)[::-1];nv=nv[ii];nu=nu[:,ii]
print("nullspace incoming energy eigs",nv[:12])
print("alignment of missing-contrast priors with nullspace eigenvectors")
for key in ["target-residual","q-remove-gauge-and-inputmean","original"]:
    z=qs[key]
    print(key,nu[:,:10].T@z)
np.savez("/work/geometry.npz", C=C,r=r,rN=rN,tmr=tmr,qnr=qnr,H=H,G=G,P=P,y=y)
