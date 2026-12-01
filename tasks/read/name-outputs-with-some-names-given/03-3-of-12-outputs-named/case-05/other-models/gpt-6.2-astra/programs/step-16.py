# WHY: Use folded weight-row Gram equations (and the bias/DC equations) to estimate a low-complexity natural color and spatial kernel metric.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=160)
src=r'''
import numpy as np
from scipy.optimize import nnls
def inpmetric(W,N=128,lam=.08):
 k=W['conv1_w']
 # orthogonal luminance and chromatic axes for the filter metric
 p=np.array([[1.,1,1],[1,0,-1],[-.5,1,-.5]])
 p/=np.linalg.norm(p,axis=1,keepdims=True)
 proj=np.einsum('ocij,ac->oaij',k,p)
 f=np.fft.fft2(proj,s=(N,N),axes=(-2,-1))
 fx=np.fft.fftfreq(N)*N
 fy,fx=np.meshgrid(fx,fx,indexing='ij')
 r=np.hypot(fy,fx)
 # exponentially decaying correlation basis over several length scales
 ls=[.0,.8,2.5,9,35]
 # wrapped exponential defined instead by normalized positive spectra
 fq=(np.sin(np.pi*fx/N)**2+np.sin(np.pi*fy/N)**2)*4
 sp=np.stack([(1+v*v*fq)**-1.5 for v in ls])
 sp/=sp.mean((1,2),keepdims=True)
 gr=np.einsum('oaxy,lxy->oal',abs(f)**2,sp)/N**2
 g=gr.reshape(len(k),-1)
 # ridge prior mildly favors smoother luminance and less chromatic noise
 prior=np.array([[.01,.05,.15,.9,1.45],[.0008,.003,.035,.14,.13],[.0006,.002,.01,.035,.035]]).flatten()
 targ=np.ones(len(k))
 # fit magnitudes by weight-only equal gain assumption
 val=nnls(np.r_[g,np.diag(lam/(.16+prior))],np.r_[targ,lam*prior/(.16+prior)])[0].reshape(3,len(ls))
 C=np.einsum('al,lxy,ai,aj->xyij',val,sp,p,p)
 return C,val,g@val.flatten()
'''
open('/work/metric.py','w').write(src);exec(src)
C,val,en=inpmetric(W)
dc=W['conv1_w'].sum((2,3));b=W['conv1_b']
mu=np.linalg.lstsq(dc,-b,rcond=None)[0]
print('mean estimate R,G,B',mu,'residual',np.std(b+dc@mu))
print('estimated variances by scale (lum, red-blue, excess-green)',val)
print('total color metric',C.mean((0,1)))
print('implied conv1 weight energies',en)
