# WHY: Derive covariance-weighted reduction quantities solely from weights and the public input law, including persistent controls and rare correlated pulses.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
L=np.load("/work/linear_analysis.npz"); R=np.load("/work/reduction.npz")
f,g,U=R["f"],R["g"],R["U"]
# Analytic stationary autocovariances of the eight input channels.
cov=np.zeros((49,8,8))
vcontrol=np.mean((np.arange(-64,65)/64)**2)
amps=np.arange(16,65)
vnoise=np.mean(amps*(amps+1)/(3*64**2))
vpulse=np.mean((np.arange(32,65)/64)**2)
for k in range(49):
    cov[k,:3,:3]=np.eye(3)*vcontrol*np.mean(np.maximum(np.arange(8,49)-k,0))/28
    if k==0:
        cov[k,3:6,3:6]=np.eye(3)*vnoise
    pulse=vpulse*np.mean(np.maximum(np.arange(1,4)-k,0))/25
    cov[k,6:,6:]=pulse*np.array([[1,.25],[.25,.75]])
qeff=g[:,:8]@cov[0]@g[:,:8].T
fk=np.eye(15)
for k in range(1,49):
    fk=fk@f
    a=fk@g[:,:8]@cov[k]@g[:,:8].T
    qeff+=a+a.T
Pcov=solve_discrete_lyapunov(f,qeff)
# A resolvent-based weight column protects the affine component; no input trajectory is evaluated.
bias_resolvent=np.linalg.solve(np.eye(15)-f,g[:,8])
Pbias=np.outer(bias_resolvent,bias_resolvent)
Pwhitebias=solve_discrete_lyapunov(f,np.outer(g[:,8],g[:,8]))
P=Pcov+Pbias+Pwhitebias
print("input variance",np.diag(cov[0]))
print("P spectrum",np.linalg.eigvalsh(P))
E,Z=np.linalg.eig(f)
Zi=np.linalg.inv(Z)
print("Core modal weight diagnostics:")
for i in np.argsort(-abs(E)):
    b=Zi[i]@g
    print("eig",np.round(E[i],6),"input magnitudes",np.round(abs(b),6),
          "coupling norm",round(np.linalg.norm(L["D"]@U@Z[:,i]),3))
D=L["D"].copy()
for name,rs,zs,ns,vs in (("plain",1,1,1,1),("gate",.25,.5,1,2),("readout",.25,.5,1,5)):
    weights=[]
    for p in ("A","B"):
        n=len(L[p+"_N"])
        weights.extend([rs]*n+[zs]*n+[ns]*n+[vs]*4)
    d=np.asarray(weights)[:,None]*(D@U)
    Q=solve_discrete_lyapunov(f.T,d.T@d)
    Rc=np.linalg.cholesky((P+P.T)/2)
    Ro=np.linalg.cholesky((Q+Q.T)/2)
    ub,s,vh=np.linalg.svd(Ro.T@Rc)
    T=Rc@vh.T/np.sqrt(s)[None,:]
    Ti=ub.T@Ro.T/np.sqrt(s)[:,None]
    print(name,"weighted singular values",s)
    print(name,"reduced poles",np.linalg.eigvals(Ti[:13]@f@T[:,:13]))
np.savez("/work/law_covariance.npz",cov=cov,P=P,Pcov=Pcov,Pbias=Pbias,Pwhitebias=Pwhitebias)
