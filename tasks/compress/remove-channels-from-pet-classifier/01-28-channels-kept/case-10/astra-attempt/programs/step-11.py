# WHY: Audit the chosen weight-only solution, record its hash, and prepare synthetic inputs solely for a subsequent frozen-file diagnostic.
import numpy as np, sys, hashlib
from pathlib import Path
sys.path.insert(0,'/work')
from tensor_objective_v2 import coefficients
Z=np.load('/work/tensor_setup_v2.npz'); Q=np.load('/work/factor_best.npz')
U=Q['U']; t=Q['t']; D=Q['D']; Bm=Z['Bm']; Dm=Z['L']@D
N=Z['N']; cs=Z['cs']; ct=coefficients(t)[0]
ss=N@N.T; st=N@U.T; tt=U@U.T
print('final normalized offsets',np.round(t,4))
for j,p in enumerate(Z['degrees']):
    S=Bm*cs[j]; C=Dm*ct[j]
    total=np.sum((S.T@S)*ss**p)
    residual=total-2*np.sum((S.T@C)*st**p)+np.sum((C.T@C)*tt**p)
    if p<=6: print('tensor order',p,'source energy',total,'residual',residual)
print('quadratic trace residual',np.linalg.norm(Bm@cs[1]-Dm@ct[1])**2)
file=Path('/work/answer.npz')
digest=hashlib.sha256(file.read_bytes()).hexdigest()
Path('/work/frozen_answer.sha256').write_text(digest)
print('frozen SHA256',digest)
# No network is evaluated here. These are procedural, bounded diagnostic images.
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(1024)
inputs=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
inputs.append(np.zeros((3,64,64)))
inputs.append(np.full((3,64,64),-1.0))
inputs.append(np.stack([xx,yy,(xx+yy)/2]))
inputs.append(np.stack([np.sin(5*xx),np.cos(4*yy),np.sin(3*(xx+yy))]))
for sigma in [1.,2.,4.,8.]:
    x=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    x=x/(x.std()+1e-12)*.65
    x+=rng.uniform(-.4,.4,(3,1,1))
    inputs.append(np.clip(x,-2.,2.))
inputs=np.asarray(inputs,dtype=np.float32)
np.save('/work/diagnostic_inputs.npy',inputs)
print('diagnostic input shape/range',inputs.shape,float(inputs.min()),float(inputs.max()))
