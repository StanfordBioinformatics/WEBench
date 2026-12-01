# WHY: Inspect spectral allocation, short-lag covariance and interior-vs-padded filter norms of the weight-derived metric.
import sys
sys.path.insert(0,'/work')
from prior import *
p=np.load('/work/prior.npz')['p']
for pp in (pars0,p):
 s=spec_rgb(pp)
 K=np.fft.ifft2(s).real
 print("Y covariance/correlation")
 Y=K.mean((0,1))
 print(Y[0,0], (Y[:12,0]/Y[0,0]).round(3), (Y[0,:12]/Y[0,0]).round(3))
 print("radial powers", [round(s.mean((0,1))[rad2<=f*f].sum()/s.mean((0,1)).sum(),3) for f in [.04,.10,.18,.25,.35,.5]])
w=W['conv1_w'].reshape(-1,3,15)
k=K[:,:,D[0],D[1]]
def n(m):
 return np.einsum('icp,cdpq,idq->i',w,k*m,w,optimize=True)
print("relative norm interior / including boundary", np.round((n(1)/n(mask))**.5,2))
