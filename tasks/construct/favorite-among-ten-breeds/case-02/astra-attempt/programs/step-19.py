# WHY: Apply a bounded, regularized alignment of full input-space weight products through paired-head differences; no network is evaluated.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, shutil, time
from scipy.signal import fftconvolve
sys.path.insert(0,'/work')
from weight_metrics import patch_metric,direction_from_scale
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
im=np.load('/work/input_metric.npz'); ff=np.load('/work/front_factors_gram.npz')
bf=np.load('/work/bottleneck_factors.npz'); hs=np.load('/work/head_factors.npz')
ans0=np.load('/work/answer.npz')
ans={k:ans0[k].copy() for k in ans0.files}
shutil.copyfile('/work/answer.npz','/work/answer_before_global_alignment.npz')
with open('/work/tail_metrics.pkl','rb') as f: metric4,_=pickle.load(f)
start=time.time()
def transpose_coeff(B,w,shape,stride=1,dilation=1,groups=1):
    tasks,out,ho,wo=B.shape; hi,wi=shape
    _,ing,kh,kw=w.shape; og=out//groups
    C=np.zeros((tasks,ing*groups,hi,wi))
    for ky in range(kh):
        dy=(ky-kh//2)*dilation
        sy=max(0,(-dy+stride-1)//stride)
        ey=min(ho,(hi-1-dy)//stride+1)
        if ey<=sy: continue
        for kx in range(kw):
            dx=(kx-kw//2)*dilation
            sx=max(0,(-dx+stride-1)//stride)
            ex=min(wo,(wi-1-dx)//stride+1)
            if ex<=sx: continue
            for g in range(groups):
                block=np.einsum('toyx,oi->tiyx',
                    B[:,g*og:(g+1)*og,sy:ey,sx:ex],
                    w[g*og:(g+1)*og,:,ky,kx],optimize=True)
                C[:,g*ing:(g+1)*ing,sy*stride+dy:(ey-1)*stride+dy+1:stride,
                  sx*stride+dx:(ex-1)*stride+dx+1:stride]+=block
    return C
def fixed_gate(m,b):
    return np.clip(m/np.maximum(2*m-b,.02),.02,.98)
s=z['subset'].astype(int)
F=z['fc2_w'][s].copy(); F-=F.mean(0)
phead=fixed_gate(hs['mHsource'],hs['betaH'])
coef=(F*phead[None,:])@z['fc1_w']
B=np.broadcast_to((coef*hs['gate6'][None,:])[:,:,None,None]/64,(10,128,8,8)).copy()
B=transpose_coeff(B,z['conv6_w'],(8,8))
B*=fixed_gate(a['m5'],bf['source_beta5'])[None,:,None,None]
B=transpose_coeff(B,z['conv5_w'],(8,8))
B*=bf['gate4'][None,:,None,None]
B=B+transpose_coeff(B,z['conv4_w'],(8,8),groups=4)
bp3=z['conv3_b']+a['k3']@a['m2']+a['m3']
B*=fixed_gate(a['m3'],bp3)[None,:,None,None]
B=np.repeat(np.repeat(B,2,axis=2),2,axis=3)/4
B=transpose_coeff(B,z['conv3_w'],(16,16),dilation=2)
bp2=z['conv2_b']+a['k2']@a['m1']
B*=fixed_gate(a['m2'],bp2)[None,:,None,None]
B=transpose_coeff(B,z['conv2_w'],(32,32),stride=2)
bp1=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
B*=fixed_gate(a['m1'],bp1)[None,:,None,None]
source_coeff=transpose_coeff(B,z['conv1_w'],(64,64),stride=2)
# The first 24 head units have exact negative partners.
assert np.max(np.abs(ans['f1_w'][:24]+ans['f1_w'][24:]))<1e-9
B=ans['f1_w'][:24].reshape(24,16,8,8)
B=B*fixed_gate(bf['m5'],bf['beta5'])[None,:,None,None]
B=transpose_coeff(B,ans['c4_w'],(8,8))
B*=fixed_gate(ff['m3'],ff['beta3'])[None,:,None,None]
B=transpose_coeff(B,ans['c3_w'],(16,16),stride=2)
B*=fixed_gate(ff['m2'],ff['beta2'])[None,:,None,None]
B=transpose_coeff(B,ans['c2_w'],(32,32),stride=2)
B*=fixed_gate(ff['m1'],ff['beta1'])[None,:,None,None]
latent_coeff=transpose_coeff(B,ans['c1_w'],(64,64),stride=2)
positions=np.array([(y,x) for y in range(8) for x in range(8)])
C4=patch_metric(metric4,positions,positions)
newbeta=ans['f1_b']+ans['f1_w']@np.repeat(bf['m5'],64)
headscale=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',ans['f1_w'],C4,ans['f1_w'],optimize=True),1e-12))
headmean=direction_from_scale(headscale,newbeta)
ph=fixed_gate(headmean,newbeta)
effective=ans['f2_w'][:,:24]*ph[None,:24]-ans['f2_w'][:,24:]*ph[None,24:]
current_coeff=np.einsum('ta,aijk->tijk',effective,latent_coeff,optimize=True)
error=source_coeff-current_coeff
# Apply the stationary input weight metric to coefficient tensors by FFT convolution.
u=[np.array([1,1,1])/np.sqrt(3),np.array([1,-1,0])/np.sqrt(2),np.array([1,1,-2])/np.sqrt(6)]
spec=[]
for ci,lens in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
    for ell in lens: spec.append((ci,ell))
yy,xx=np.mgrid[-63:64,-63:64]; r2=yy*yy+xx*xx
def metric_apply(coeff):
    result=np.zeros_like(coeff)
    for amp,(ci,ell) in zip(im['coefficients'],spec):
        if amp<1e-12: continue
        plane=np.einsum('tcij,c->tij',coeff,u[ci])
        if ell==0:
            filtered=plane
        else:
            kernel=np.exp(-r2/(2*ell*ell))[None,:,:]
            filtered=fftconvolve(plane,kernel,mode='same',axes=(1,2))
        result+=amp*filtered[:,None,:,:]*u[ci][None,:,None,None]
    return result
CL=metric_apply(latent_coeff).reshape(24,-1)
Lf=latent_coeff.reshape(24,-1)
gram=Lf@CL.T
rhs=error.reshape(10,-1)@CL.T
# Regularize by total head-feature weight variance, not merely its input-linear part.
headgram=ans['f1_w'][:24]@C4@ans['f1_w'][:24].T
ridge=1e-5*np.trace(headgram)/24
delta=np.linalg.solve(gram+.25*headgram+ridge*np.eye(24),rhs.T).T
limit=.20*np.linalg.norm(ans['f2_w'])/np.sqrt(2)
dn=np.linalg.norm(delta)
if dn>limit: delta*=limit/dn
before=float(np.sum(error*metric_apply(error)))
remaining=error-np.einsum('ta,aijk->tijk',delta,latent_coeff,optimize=True)
after=float(np.sum(remaining*metric_apply(remaining)))
source_energy=float(np.sum(source_coeff*metric_apply(source_coeff)))
ans['f2_w'][:,:24]+=delta
ans['f2_w'][:,24:]-=delta
ans['f2_b']-=delta@newbeta[:24]
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez('/work/global_alignment_summary.npz',delta=delta,before=before,after=after,
         source_energy=source_energy,latent_gram=gram,head_gram=headgram)
print('Global coefficient relative error before/after',np.sqrt(before/source_energy),np.sqrt(after/source_energy))
print('Relative output-weight change',np.sqrt(2)*np.linalg.norm(delta)/np.linalg.norm(ans0['f2_w']))
print('Input-linear / total head metric traces',np.trace(gram),np.trace(headgram))
print('Final tensor norms',[(k,float(np.linalg.norm(v))) for k,v in ans.items()])
print('Elapsed',time.time()-start)
'''
open('/work/align_global_coefficients.py','w').write(script)
exec(script)
