# WHY: Finalize the corrected weight-only design, verify tensor-level bounds, and prepare inputs solely for sanctioned runtime sanity checks.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, hashlib, json
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry_pixel.npz')
P=np.load('/work/audit_prototypes.npz')
H=np.load('/work/full_prefix_correction.npz')
N={k:np.asarray(v).copy() for k,v in np.load('/work/answer.npz').items()}
full_f=H['full_f1']; Knew=H['Knew']; centers=G['head_center']
EH=embed_weights(Knew,P['C3new'],spatial_metric(8,8,.45))
head_dict=np.c_[EH,centers]
vhead=G['importance_head']
audit={}
text=open('/work/build_candidate.py').read()
exec(text[text.index('def positive_dictionary'):text.index('# Subset-specific')])
chosen,_=positive_dictionary(head_dict,head_dict,48,vhead,'final_head')

norms=np.maximum(np.linalg.norm(head_dict,axis=1),1e-12)
unit=head_dict/norms[:,None]
protoE=head_dict[chosen].copy()
protoF=full_f[chosen].copy()
protoC=centers[chosen].copy()
iw=vhead*norms*norms
previous=None
for iteration in range(40):
    Up=protoE/np.maximum(np.linalg.norm(protoE,axis=1,keepdims=True),1e-12)
    assignment=np.argmax(unit@Up.T,axis=1)
    if previous is not None and np.array_equal(previous,assignment):break
    previous=assignment.copy()
    for j in range(48):
        ids=np.where(assignment==j)[0]
        if not len(ids):continue
        z=iw[ids];z/=z.sum()
        e=z@unit[ids]
        scale=(z@norms[ids])/max(np.linalg.norm(e),1e-12)
        protoE[j]=scale*e
        protoF[j]=scale*np.einsum('i,iohw->ohw',z,full_f[ids]/norms[ids,None,None,None])
        protoC[j]=scale*(z@(centers[ids]/norms[ids]))
S=np.c_[head_dict,1.5*np.linalg.norm(head_dict,axis=1)]
BP=np.c_[protoE,1.5*np.linalg.norm(protoE,axis=1)]
small=BP@BP.T
chol=np.linalg.cholesky(small+1e-8*np.mean(np.diag(small))*np.eye(48))
rhs=solve_triangular(chol,(S@BP.T).T,lower=True)
MH=np.array([nnls(chol.T,rhs[:,i],maxiter=960)[0] for i in range(128)])
error=np.sum(vhead[:,None]*(head_dict-MH@protoE)**2)/np.sum(vhead[:,None]*head_dict**2)
source_mu=relu_gaussian_mean(centers,np.linalg.norm(EH,axis=1))
proto_mu=relu_gaussian_mean(protoC,np.linalg.norm(protoE[:,:-1],axis=1))
V=D['fc2_w'][D['subset'].astype(int)].copy();V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy();vb-=vb.mean()
N.update(f1_w=protoF.reshape(48,1024),f1_b=protoC-protoF.sum((1,2,3)),
         f2_w=V@MH,f2_b=vb+V@(source_mu-MH@proto_mu))
N={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in N.items()}
assert len(N)==12 and sum(v.size for v in N.values())==69434
assert all(np.isfinite(v).all() for v in N.values())
np.savez('/work/answer.npz',**N)

# Conservative magnitude bounds over all inputs with |x| <= 100.
# These are interval/L1 weight bounds, not evaluations at any input.
bound=np.full(3,100.)
bounds={}
for name in ['c1','c2','c3','c4']:
    bound=1.001*(np.sum(np.abs(N[name+'_w']),axis=(2,3))@bound+np.abs(N[name+'_b']))
    bounds[name]=float(bound.max())
bound=1.001*(np.abs(N['f1_w'])@np.repeat(bound,64)+np.abs(N['f1_b']))
bounds['f1']=float(bound.max())
bound=1.001*(np.abs(N['f2_w'])@bound+np.abs(N['f2_b']))
bounds['logits']=float(bound.max())
assert max(bounds.values())<1e30

# No neural computation is performed while creating these sanity-check inputs.
yy,xx=np.meshgrid(np.arange(64),np.arange(64),indexing='ij')
inputs=np.zeros((4,3,64,64),dtype=np.float64)
inputs[1]=np.stack([4*xx/63-2,4*yy/63-2,2*(xx+yy)/63-2])
checker=2*((xx//4+yy//4)%2)-1
inputs[2]=np.stack([2*checker,-2*checker,checker])
inputs[3]=np.stack([100*(2*(xx%2)-1),100*(2*(yy%2)-1),100*(2*((xx+yy)%2)-1)])
np.save('/work/sanity_inputs.npy',inputs)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
metadata={'sha256':digest,'numbers':69434,'final_head_weight_error':float(error),
          'magnitude_bounds':bounds,'photograph_tests':0,
          'construction':'weight-only prototypes, centered affine suffix, positive rank-16 bottleneck, trusted coefficient corrections'}
open('/work/final_design.json','w').write(json.dumps(metadata,indent=2))
print("Final head relative squared weight error:",round(float(error),6))
print("Conservative magnitude bounds:",bounds)
print("Frozen answer SHA256:",digest)
print("Saved /work/answer.npz and four runtime-only sanity inputs.")
