# WHY: Build a fixed polynomial weight-geometry design, and prepare input-only diagnostic transformations.
import numpy as np
from scipy.ndimage import shift
z=np.load('/work/source_arrays.npz')
A,b,M,L,D1,D2,X=[z[k] for k in ['W','b','M','L','D1','D2','X_cal']]
mu=X.mean(0)
S=(X-mu).T@(X-mu)/3
Q=D1@D1.T
n=np.sqrt(np.diag(Q))
R=np.clip(Q/np.outer(n,n),-1,1)
# A PSD polynomial kernel on decoder weight rows, with no network execution.
P=Q+(np.outer(n,n)/np.pi)*(R**2+R**4/12)
CP=D2@P@D2.T
CB=(D2*np.diag(Q))@D2.T
C=np.outer(mu,mu)+0.2*S+0.8*np.trace(S)*(0.75*CP/np.trace(CP)+0.25*CB/np.trace(CB))
C+=0.005*np.trace(S)/64*np.eye(64)
F=M.T@M+(8/np.exp(6))*L.T@L
Qe=A@C@A.T+np.outer(b,b)
ne=np.sqrt(np.diag(Qe))
G=F*(1+(2/np.pi)*np.arcsin(np.clip(Qe/np.outer(ne,ne),-1,1)))
G+=1e-7*np.trace(G)/128*np.eye(128)
def roots(T):
    v,q=np.linalg.eigh((T+T.T)/2)
    return (q*np.sqrt(v))@q.T,(q/np.sqrt(v))@q.T
cs,ci=roots(C);gs,gi=roots(G)
u,s,v=np.linalg.svd(gs@A@cs,full_matrices=False)
np.savez('/work/polynomial_geometry.npz',
         U=(gi@u[:,:32])*np.sqrt(s[:32]),
         V=(np.sqrt(s[:32])[:,None]*v[:32])@ci)
np.savez('/work/polynomial_geometry_metric.npz',C=C,G=G)
print('Polynomial geometry metric tail fraction:',np.sum(s[32:]**2)/np.sum(s**2))
for j,delta in enumerate([(0,-.5),(0,.5),(-.5,0),(.5,0)]):
    Y=np.array([shift(x.reshape(8,8),delta,order=1,mode='constant',cval=0).reshape(64) for x in X])
    np.save(f'/work/translated_{j}.npy',Y)
print('Saved four diagnostic batches, four images each.')
