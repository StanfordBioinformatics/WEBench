# WHY: Match complete early-layer weight products under a fixed PSD metric, with a 15% coefficient-norm trust region and no image evaluations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, time
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
H=np.load('/work/coefficient_correction_audit.npz')
PM=np.load('/work/pixel_weight_metric.npz')
N={k:np.asarray(v) for k,v in np.load('/work/answer.npz').items()}

def compose_readout(a,w,input_size,stride,padding):
    # Formal coefficient composition, not a forward convolution on input samples.
    if np.isscalar(padding): padding=(padding,padding)
    n,o,h,ww=a.shape
    out=np.zeros((n,w.shape[1],input_size,input_size))
    for ky in range(w.shape[2]):
        yy=np.arange(h)*stride+ky-padding[0]
        vy=np.where((yy>=0)&(yy<input_size))[0]; iy=yy[vy]
        for kx in range(w.shape[3]):
            xx=np.arange(ww)*stride+kx-padding[1]
            vx=np.where((xx>=0)&(xx<input_size))[0]; ix=xx[vx]
            block=a[:,:,vy[:,None],vx[None,:]]
            out[:,:,iy[:,None],ix[None,:]]+=np.einsum('nohw,oi->nihw',block,w[:,:,ky,kx],optimize=True)
    return out

# Source coefficient product.
wide=np.zeros((96,64,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*D['conv3_w']
narrow_norm=np.linalg.norm(embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,2)),axis=1)
wide_norm=np.linalg.norm(embed_weights(wide,G['C2'],spatial_metric(6,6,.55)),axis=1)
wide*=np.clip(narrow_norm/np.maximum(wide_norm,1e-10),.5,4)[:,None,None,None]
g3=ndtr(P['pool_beta']/G['sigma3'])
T=compose_readout(G['K']*g3[None,:,None,None],wide,16,2,2)
T*=ndtr(R['beta2']/G['sigma2'])[None,:,None,None]
T=compose_readout(T,D['conv2_w'],32,2,(2,1))
T*=ndtr(R['beta1']/G['sigma1'])[None,:,None,None]
T=compose_readout(T,D['conv1_w'],64,2,(1,2))

# Candidate coefficient product in a whitened c4 basis.
B=N['c4_w'][:,:,0,0]
L4=psqrt(B@P['C3new']@B.T)
I4=psqrt(B@P['C3new']@B.T,inverse=True)
gates=[]
for n,mu,prev,size in [(1,P['mu1'],R['m0'],64),(2,P['mu2'],P['mu1'],32),(3,P['mu3'],P['mu2'],16)]:
    beta=N[f'c{n}_b']+average_sum(N[f'c{n}_w'],size,stride=2)@prev
    sigma=scale_from_direction(mu,beta)
    gates.append(ndtr(beta/sigma))
effective=np.einsum('ai,i,ijhw->ajhw',I4@B,gates[2],N['c3_w'],optimize=True)
A=np.zeros((16,8,8,32,16,16))
for y in range(8):
    for x in range(8):
        for ky in range(3):
            iy=2*y+ky-1
            if not 0<=iy<16: continue
            for kx in range(3):
                ix=2*x+kx-1
                if 0<=ix<16:A[:,y,x,:,iy,ix]=effective[:,:,ky,kx]
A=A.reshape(1024,32,16,16)
A*=gates[1][None,:,None,None]
A=compose_readout(A,N['c2_w'],32,2,1)
A*=gates[0][None,:,None,None]
A=compose_readout(A,N['c1_w'],64,2,1)

# Apply the inferred PSD pixel metric directly to coefficient banks.
colors=PM['colors']; theta=PM['theta'].reshape(3,-1); lengths=PM['lengths']
distance=(np.arange(64)[:,None]-np.arange(64)[None,:])**2
spatial=[np.exp(-distance/(2*ell*ell)) for ell in lengths]
def apply_pixel_metric(bank):
    modes=np.einsum('nchw,kc->nkhw',bank,colors,optimize=True)
    result=.002*bank
    for k in range(3):
        acc=np.zeros((len(bank),64,64))
        for j,S in enumerate(spatial):
            if theta[k,j]<1e-9: continue
            z=np.einsum('nhw,ha->naw',modes[:,k],S,optimize=True)
            z=np.einsum('naw,wb->nab',z,S,optimize=True)
            acc+=theta[k,j]*z
        result+=acc[:,None]*colors[k][None,:,None,None]
    return result.reshape(len(bank),-1)

AC=apply_pixel_metric(A)
TC=apply_pixel_metric(T)
A=A.reshape(1024,-1); T=T.reshape(128,-1)
Q0=np.einsum('oihw,ij->ojhw',H['full_f1'],L4,optimize=True).reshape(128,1024)
importance=np.sqrt(G['importance_head']/np.mean(G['importance_head']))
Qw=Q0*importance[:,None]
Tw=T*importance[:,None]; TCw=TC*importance[:,None]
res=Tw-Qw@A
resC=TCw-Qw@AC
gram=AC@A.T
d,U=np.linalg.eigh((gram+gram.T)*.5); d=np.maximum(d,0)
rhs=(resC@A.T)@U
budget=.15*np.linalg.norm(Qw)
floor=max(1e-10,1e-8*d.max())
def dn(lam):return np.sqrt(np.sum((rhs/(d[None,:]+lam))**2))
if dn(floor)<=budget:lam=floor
else:
    upper=max(1.,d.max())
    while dn(upper)>budget:upper*=10
    lam=brentq(lambda t:dn(t)-budget,floor,upper)
delta=(rhs/(d[None,:]+lam))@U.T
Q1=Q0+delta/importance[:,None]
newres=Tw-(Qw+delta)@A
newresC=TCw-(Qw+delta)@AC
den=np.sum(Tw*TCw)
before=np.sum(res*resC)/den
after=np.sum(newres*newresC)/den
full_f=np.einsum('oihw,ij->ojhw',Q1.reshape(128,16,8,8),I4,optimize=True)
Knew=np.einsum('oihw,ij->ojhw',full_f,B,optimize=True)
np.savez('/work/full_prefix_correction.npz',full_f1=full_f,Knew=Knew,
         before=np.array(before),after=np.array(after),
         relative_change=np.array(np.linalg.norm(delta)/np.linalg.norm(Qw)))
print("Full-prefix coefficient squared error:",round(float(before),5),"->",round(float(after),5))
print("Relative coefficient change:",round(float(np.linalg.norm(delta)/np.linalg.norm(Qw)),5))
print("Saved coefficient correction; answer.npz remains the preceding completed candidate.")
