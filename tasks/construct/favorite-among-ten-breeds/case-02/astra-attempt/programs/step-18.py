# WHY: Align composed weight-coefficient tensors using exact differences of paired ReLUs; no inputs, outputs, or activations are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np, sys, pickle, shutil, time
sys.path.insert(0,'/work')
from weight_metrics import patch_metric,direction_from_scale,choose_factor
z=np.load('/work/source_weights.npz'); a=np.load('/work/centered_parts.npz')
dirs=np.load('/work/contrast_directions.npz'); ff=np.load('/work/front_factors_gram.npz')
bf=np.load('/work/bottleneck_factors.npz'); hs=np.load('/work/head_factors.npz')
sc=np.load('/work/final_scales.npz')
with open('/work/tail_metrics.pkl','rb') as f: metric4,metric6=pickle.load(f)
metric3=metric4.previous
old=np.load('/work/answer.npz')
shutil.copyfile('/work/answer.npz','/work/answer_before_alignment.npz')
start=time.time()
# Transpose composition of convolution COEFFICIENT tensors, not evaluation on an image.
def compose_coeff(B,w,groups=1):
    tasks,out,h,ww=B.shape
    _,ing,kh,kw=w.shape
    inc=ing*groups
    C=np.zeros((tasks,inc,h,ww))
    og=out//groups
    for ky in range(kh):
        dy=ky-kh//2
        oy0=max(0,-dy); oy1=min(h,h-dy)
        for kx in range(kw):
            dx=kx-kw//2
            ox0=max(0,-dx); ox1=min(ww,ww-dx)
            for g in range(groups):
                bs=B[:,g*og:(g+1)*og,oy0:oy1,ox0:ox1]
                coeff=w[g*og:(g+1)*og,:,ky,kx]
                C[:,g*ing:(g+1)*ing,oy0+dy:oy1+dy,ox0+dx:ox1+dx] += np.einsum('toyx,oi->tiyx',bs,coeff,optimize=True)
    return C
gate6=hs['gate6']
p5=np.clip(a['m5']/np.maximum(2*a['m5']-bf['source_beta5'],.02),.02,.98)
B=np.broadcast_to((z['fc1_w']*gate6[None,:])[:,:,None,None]/64,(128,128,8,8)).copy()
B=compose_coeff(B,z['conv6_w'])
B*=p5[None,:,None,None]
B=compose_coeff(B,z['conv5_w'])
B*=bf['gate4'][None,:,None,None]
B=B+compose_coeff(B,z['conv4_w'],groups=4)
Gsource=np.einsum('tihw,ir->trhw',B,ff['U3'],optimize=True).reshape(128,48,64)
# Reconstruct the uncompressed affine head used in the preceding design.
P=np.zeros((128,128,8))
for h in range(8):
    for k in range(7):
        if 0<=h-(k-3)<8:
            P[:,:,h]+=z['conv6_w'][:,:,k,0]/8
Hbar=np.einsum('ao,o,oir,ic->acr',z['fc1_w'],gate6,P,bf['U5'],optimize=True).reshape(128,128)
Cbar=hs['Cbar']; betaH=hs['betaH']
sourceHcov=z['fc1_w']@hs['covmean6']@z['fc1_w'].T
sourceHscale=np.sqrt(np.maximum(np.diag(sourceHcov),1e-12))
current=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',Hbar,Cbar,Hbar,optimize=True),1e-12))
Hbar*=np.clip(sourceHscale/current,.75,1.6)[:,None]
H=np.repeat(Hbar.reshape(128,16,8,1)/8,8,axis=3).reshape(128,16,64)
cw4=old['c4_w'][:,:,0,0]
beta4=bf['beta5']; m4=bf['m5']
p4=np.clip(m4/np.maximum(2*m4-beta4,.02),.02,.98)
J4=p4[:,None]*cw4
Gcurrent=np.einsum('tcp,ci->tip',H,J4,optimize=True)
E=(Gsource-Gcurrent).reshape(128,-1)
positions=np.array([(y,x) for y in range(8) for x in range(8)],int)
C3=patch_metric(metric3,positions,positions)
C3=(C3+C3.T)/2
K=cw4[:8]
assert np.max(np.abs(cw4[8:]+K))<1e-10
Cxz=np.einsum('cpdq,ad->cpaq',C3.reshape(48,64,48,64),K,optimize=True).reshape(3072,512)
Czz=np.einsum('ac,cpbq->apbq',K,Cxz.reshape(48,64,8,64),optimize=True).reshape(512,512)
ridge=.01*np.trace(Czz)/512
correction=np.linalg.solve(Czz+ridge*np.eye(512),(E@Cxz).T).T.reshape(128,8,64)
H[:,:8]+=correction; H[:,8:]-=correction
Gcorrected=np.einsum('tcp,ci->tip',H,J4,optimize=True)
def tensor_norm(T,C):
    X=T.reshape(T.shape[0],-1)
    return np.sqrt(max(0,float(np.sum((X@C)*X))))
print('Head fixed-gate coefficient error, before/after',
      tensor_norm(Gsource-Gcurrent,C3)/tensor_norm(Gsource,C3),
      tensor_norm(Gsource-Gcorrected,C3)/tensor_norm(Gsource,C3))
# Compress the now spatially nonuniform head.
C4=patch_metric(metric4,positions,positions); C4=(C4+C4.T)/2
reg=.002*np.trace(C4)/1024
L=np.linalg.cholesky(C4+reg*np.eye(1024))
Hflat=H.reshape(128,1024)
A=np.c_[Hflat@L,betaH]
Uh,Vh,kind=choose_factor(A,48,dirs['F'],'f1 aligned')
newH=np.linalg.solve(L.T,Vh[:,:-1].T).T
newbeta=Vh[:,-1]
newscale=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newH,C4,newH,optimize=True),1e-12))
mnew=direction_from_scale(newscale,newbeta)
msource=direction_from_scale(sourceHscale,betaH)
F=dirs['F']
f2=F@Uh
s=z['subset'].astype(int)
b2=z['fc2_b'][s].copy(); b2-=b2.mean()
b2+=F@(msource-Uh@mnew)
# Align final class coefficient products through exact head-pair differences.
if kind=='paired':
    assert np.max(np.abs(newH[:24]+newH[24:]))<1e-9
    pnew=np.clip(mnew/np.maximum(2*mnew-newbeta,.02),.02,.98)
    psrc=np.clip(msource/np.maximum(2*msource-betaH,.02),.02,.98)
    headG=np.einsum('tcp,ci->tip',newH.reshape(48,16,64),J4,optimize=True).reshape(48,3072)
    targetClass=(F*psrc[None,:])@Gsource.reshape(128,3072)
    oldClass=(f2*pnew[None,:])@headG
    latent=headG[:24]
    gram=latent@C3@latent.T
    regc=.02*np.trace(gram)/24
    dc=np.linalg.solve(gram+regc*np.eye(24),((targetClass-oldClass)@C3@latent.T).T).T
    f2[:,:24]+=dc; f2[:,24:]-=dc
    b2-=dc@newbeta[:24]
    newClass=(f2*pnew[None,:])@headG
    print('Class fixed-gate coefficient error, before/after',
          tensor_norm(targetClass-oldClass,C3)/tensor_norm(targetClass,C3),
          tensor_norm(targetClass-newClass,C3)/tensor_norm(targetClass,C3))
answer={k:np.asarray(old[k],dtype=np.float64) for k in old.files}
answer['f1_w']=newH
answer['f1_b']=newbeta-newH@np.repeat(bf['m5'],64)
answer['f2_w']=f2
answer['f2_b']=b2
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez('/work/alignment_summary.npz',head_kind=np.array(kind),newbeta=newbeta,
         correction_norm=np.linalg.norm(correction),final_bias=b2)
open('/work/head_design.txt','w').write(kind+' with coefficient alignment')
print('Final bias',b2)
print('All finite',all(np.isfinite(v).all() for v in answer.values()),'elapsed',time.time()-start)
'''
open('/work/align_head_coefficients.py','w').write(script)
exec(script)
