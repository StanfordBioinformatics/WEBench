# WHY: Match composed convolution/readout weight tensors within a fixed trust region, then compress head weight directions; no network outputs or activations are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil, time
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq, nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
N={k:np.asarray(v).copy() for k,v in np.load('/work/candidate_prototypes.npz').items()}
shutil.copy('/work/answer.npz','/work/candidate_before_coefficient_correction.npz')

def adjoint_stride_weights(readouts,w,input_size=16,stride=2,padding=2):
    # Rows are readout coefficient tensors, not input examples.
    n,o,h,ww=readouts.shape
    result=np.zeros((n,w.shape[1],input_size,input_size))
    for ky in range(w.shape[2]):
        yy=np.arange(h)*stride+ky-padding
        vy=np.where((yy>=0)&(yy<input_size))[0]
        iy=yy[vy]
        for kx in range(w.shape[3]):
            xx=np.arange(ww)*stride+kx-padding
            vx=np.where((xx>=0)&(xx<input_size))[0]
            ix=xx[vx]
            block=readouts[:,:,vy[:,None],vx[None,:]]
            coeff=np.einsum('nohw,oi->nihw',block,w[:,:,ky,kx],optimize=True)
            result[:,:,iy[:,None],ix[None,:]]+=coeff
    return result

# A full-support reference kernel for the third convolution and its average-pool surrogate.
mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],P['c2_merge'],optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*mixed
src_norm=np.linalg.norm(embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,2)),axis=1)
wide_norm=np.linalg.norm(embed_weights(wide,P['C2new'],spatial_metric(6,6,.55)),axis=1)
wide*=np.clip(src_norm/np.maximum(wide_norm,1e-10),.5,4)[:,None,None,None]
source_gate=ndtr(P['pool_beta']/G['sigma3'])
reference=adjoint_stride_weights(G['K']*source_gate[None,:,None,None],wide)

# Candidate coefficient operator, expressed in a whitened c4 channel basis.
B=N['c4_w'][:,:,0,0]
beta3=N['c3_b']+average_sum(N['c3_w'],16,stride=2)@P['mu2']
sigma3p=scale_from_direction(P['mu3'],beta3)
target_gate=ndtr(beta3/sigma3p)
C4metric=B@P['C3new']@B.T
L4=psqrt(C4metric); I4=psqrt(C4metric,inverse=True)
effective=np.einsum('ai,i,ijhw->ajhw',I4@B,target_gate,N['c3_w'],optimize=True)
operator=np.zeros((16,8,8,32,16,16))
for y in range(8):
    for x in range(8):
        for ky in range(3):
            iy=2*y+ky-1
            if not 0<=iy<16: continue
            for kx in range(3):
                ix=2*x+kx-1
                if 0<=ix<16:
                    operator[:,y,x,:,iy,ix]=effective[:,:,ky,kx]
operator=operator.reshape(1024,32,16,16)
L2=psqrt(P['C2new'])
Lspace=psqrt(.55**abs(np.arange(16)[:,None]-np.arange(16)[None,:]))
def metric_embed_bank(a):
    a=np.einsum('nihw,ij->njhw',a,L2,optimize=True)
    a=np.einsum('nihw,ha->niaw',a,Lspace,optimize=True)
    a=np.einsum('niaw,wb->niab',a,Lspace,optimize=True)
    return a.reshape(len(a),-1)
A=metric_embed_bank(operator)
T=metric_embed_bank(reference)
Q0=np.einsum('oihw,ij->ojhw',P['full_f1'],L4,optimize=True).reshape(128,1024)
importance=np.sqrt(G['importance_head']/np.mean(G['importance_head']))
Qw=Q0*importance[:,None]
Tw=T*importance[:,None]
residual=Tw-Qw@A
gram=A@A.T
eigen,U=np.linalg.eigh((gram+gram.T)*.5)
eigen=np.maximum(eigen,0)
rhs=(residual@A.T)@U
budget=.25*np.linalg.norm(Qw)
floor=max(1e-10,1e-8*eigen.max())
def correction_norm(lam):
    return np.sqrt(np.sum((rhs/(eigen[None,:]+lam))**2))
if correction_norm(floor)<=budget:
    lam=floor
else:
    upper=max(1.,eigen.max())
    while correction_norm(upper)>budget: upper*=10
    lam=brentq(lambda x:correction_norm(x)-budget,floor,upper)
delta=(rhs/(eigen[None,:]+lam))@U.T
Qnew=Q0+delta/importance[:,None]
old_error=np.linalg.norm(residual)**2/np.linalg.norm(Tw)**2
new_error=np.linalg.norm(Tw-(Qw+delta)@A)**2/np.linalg.norm(Tw)**2
print("Composed coefficient squared error:",round(float(old_error),5),"->",round(float(new_error),5))
print("Relative trusted coefficient change:",round(float(np.linalg.norm(delta)/np.linalg.norm(Qw)),5),
      "ridge",round(float(lam),6))
full_f=np.einsum('oihw,ij->ojhw',Qnew.reshape(128,16,8,8),I4,optimize=True)
Knew=np.einsum('oihw,ij->ojhw',full_f,B,optimize=True)
EH=embed_weights(Knew,P['C3new'],spatial_metric(8,8,.45))
centers=G['head_center']
head_dict=np.c_[EH,centers]
audit={}
text=open('/work/build_candidate.py').read()
exec(text[text.index('def positive_dictionary'):text.index('# Subset-specific')])
vhead=G['importance_head']
chosen,_=positive_dictionary(head_dict,head_dict,48,vhead,'corrected_head')

# Positive-ray prototype refinement of the corrected dense-layer weights.
norms=np.maximum(np.linalg.norm(head_dict,axis=1),1e-12)
Urows=head_dict/norms[:,None]
protoE=head_dict[chosen].copy()
protoF=full_f[chosen].copy()
protoC=centers[chosen].copy()
iw=vhead*norms*norms
previous=None
for iteration in range(40):
    Up=protoE/np.maximum(np.linalg.norm(protoE,axis=1,keepdims=True),1e-12)
    assignment=np.argmax(Urows@Up.T,axis=1)
    if previous is not None and np.array_equal(previous,assignment): break
    previous=assignment.copy()
    for j in range(48):
        ids=np.where(assignment==j)[0]
        if not len(ids): continue
        z=iw[ids]; z=z/z.sum()
        ee=z@Urows[ids]
        scale=(z@norms[ids])/max(np.linalg.norm(ee),1e-12)
        protoE[j]=scale*ee
        protoF[j]=scale*np.einsum('i,iohw->ohw',z,full_f[ids]/norms[ids,None,None,None])
        protoC[j]=scale*(z@(centers[ids]/norms[ids]))
S=np.c_[head_dict,1.5*np.linalg.norm(head_dict,axis=1)]
BP=np.c_[protoE,1.5*np.linalg.norm(protoE,axis=1)]
small=BP@BP.T
chol=np.linalg.cholesky(small+1e-8*np.mean(np.diag(small))*np.eye(48))
right=solve_triangular(chol,(S@BP.T).T,lower=True)
MH=np.array([nnls(chol.T,right[:,i],maxiter=960)[0] for i in range(128)])
head_error=np.sum(vhead[:,None]*(head_dict-MH@protoE)**2)/np.sum(vhead[:,None]*head_dict**2)
print("Refined head relative squared weight error:",round(float(head_error),5))
source_mu=relu_gaussian_mean(centers,np.linalg.norm(EH,axis=1))
proto_mu=relu_gaussian_mean(protoC,np.linalg.norm(protoE[:,:-1],axis=1))
V=D['fc2_w'][D['subset'].astype(int)].copy()
V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy(); vb-=vb.mean()
N.update(f1_w=protoF.reshape(48,1024),f1_b=protoC-protoF.sum((1,2,3)),
         f2_w=V@MH,f2_b=vb+V@(source_mu-MH@proto_mu))
N={k:np.asarray(v,dtype=np.float64) for k,v in N.items()}
np.savez('/work/answer.npz',**N)
np.savez('/work/candidate_corrected.npz',**N)
np.savez('/work/coefficient_correction_audit.npz',old_error=np.array(old_error),
         new_error=np.array(new_error),relative_change=np.array(np.linalg.norm(delta)/np.linalg.norm(Qw)),
         head_error=np.array(head_error),head_merge=MH,full_f1=full_f,Knew=Knew,
         proto_centers=protoC,proto_mu=proto_mu,source_mu=source_mu)
print("Final tensor count:",sum(v.size for v in N.values()))
print("Final head norms:",[(k,round(float(np.linalg.norm(N[k])),4)) for k in ['f1_w','f1_b','f2_w','f2_b']])
