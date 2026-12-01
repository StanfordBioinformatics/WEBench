# WHY: Set up a weight-only band-power model, and inspect how strongly the BN-folded kernel norms constrain its coefficients.
import numpy as np
code = '''
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax
w=W['conv1_w']; b=W['conv1_b']; s=w.sum((-1,-2))
M=W['cam_gain'][0]*W['cam_mix']; gamma=W['cam_gamma']; blur=W['cam_blur']
K=96
om=2*np.pi*np.fft.fftfreq(K)
yy,xx=np.meshgrid(om,om,indexing='ij')
r=np.hypot(yy,xx)/np.pi
ff=np.fft.fft2(w,s=(K,K))
# Small set of radial bands. Broad 1/f^2 prior interpolated by assignment to nearby log-freq bands.
rad=np.sqrt(r**2 + .012**2)
base=1/rad**2
base/=base.mean()
knots=np.array([.05, .18, .48, 1.])
a=np.log(rad)
bands=[]
for i in range(len(knots)):
    bands.append(base*np.interp(a,np.log(knots),np.eye(len(knots))[i]))
bands=np.array(bands)
bsum=bands.mean(axis=(1,2))
bands/=bsum[:,None,None]
def band_response(ff):
    # ff[out,c,y,x]
    return np.einsum('fiyx,fjyx,kyx->fkij',ff,ff.conj(),bands,optimize=True).real/(K*K)
# Incorporate the train-time average effect of source zero-padding for exact stride and support
pows=0.; ms=0.; sg=0.;
for dy,pdy in [(False,31/32),(True,1/32)]:
    for dx,pdx in [(0,30/32),(-1,1/32),(1,1/32)]:
        wa=w.copy()
        if dy: wa[:,:,0]=0
        if dx==-1: wa[:,:,:,:2]=0
        if dx==1: wa[:,:,:,-1:]=0
        p=pdx*pdy; sw=wa.sum((-1,-2)); ms=ms+p*sw
        sg=sg+p*sw[:,:,None]*sw[:,None,:]
        pows=pows+p*band_response(np.fft.fft2(wa,s=(K,K)))
mu=np.linalg.lstsq(ms,-b,rcond=None)[0]
pv=np.einsum('c,fcd,d->f',mu,sg-ms[:,:,None]*ms[:,None,:],mu)
# Initialize a smooth RGB covariance with a shared intensity component plus more low-pass chroma
unit=np.ones(3)/np.sqrt(3)
coldir=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]]); coldir/=np.linalg.norm(coldir,axis=1)[:,None] 
powers=np.einsum('dk,fskj,dj->fsd',coldir,pows,coldir)
'''
# coldir should be a float array (the last row makes it so)
open('/work/metric.py','w').write(code)
exec(code)
print('estimated mean RGB',mu/4+.5)
print('prior bands',bsum)
pri=np.array([3.2,.13,.03])[None,:]*bsum[:,None]*np.array([[1,1.7,1.7],[1,1,1],[1,.5,.5],[1,.3,.3]])
v=np.einsum('fsd,sd->f',powers,pri)+pv
print('nominal norm per filter under prior', np.round(np.sqrt(v),2))
print('singular values for constraining band parameters')
print(np.linalg.svd((powers*pri[None]).reshape(32,-1),compute_uv=False))
print('cam mean before gamma',.5+M@mu/4)
