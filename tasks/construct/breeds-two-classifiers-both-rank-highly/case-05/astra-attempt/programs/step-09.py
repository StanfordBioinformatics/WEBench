# WHY: Assemble the submission from weight-only transforms, shared-class head alignment, and an explicit rectified co-membership rule.
import numpy as np, sys, json
from scipy.special import ndtr
from scipy.stats import norm
sys.path.insert(0,'/work')
from weight_design import gram_conv
W=np.load('/work/source_weights.npz')
T=np.load('/work/trunk_weights.npz')
R=np.load('/work/residual_factor.npz')
H=np.load('/work/trunk_algebra.npz')
D=np.load('/work/padding_operators.npz')
s1=W['share_t1'].astype(int);s2=W['share_t2'].astype(int)

# Partial orthogonal alignment of shared class-weight prototypes.
V2=W['t2_fc_w'].copy()
V2-=V2.mean(0,keepdims=True)
V1a=W['t1_fc2_w'].copy()
V1a-=V1a.mean(0,keepdims=True)
V1b=V1a@W['t1_fc1_w']
def align_head(V1):
    V1=V1*(np.linalg.norm(V2)/np.linalg.norm(V1))
    u,s,vt=np.linalg.svd(V1[s1].T@V2[s2],full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-10))
    rotation=u[:,:rank]@vt[:rank]
    aligned=V1@rotation
    error=np.linalg.norm(aligned[s1]-V2[s2])/np.linalg.norm(V2[s2])
    return aligned,error
J1,err1=align_head(V1a)
J2,err2=align_head(V1b)
J=(J1+J2)/2
J-=J.mean(0,keepdims=True)
print('shared-head coefficient alignment residuals',err1,err2)

m4=R['ref_mean'];ratio=R['ref_max']/m4
B2=R['source_head']
B1=J[:,:96]+J[:,96:]*ratio[None,:]
B1-=B1.mean(0,keepdims=True)
B1*=np.linalg.norm(B2*m4[None,:])/np.linalg.norm(B1*m4[None,:])

# Fixed coefficient-derived gate correction for the residual factorization.
reskernel=W['t2_b4_w'].copy()
reskernel[np.arange(96),np.arange(96),1,1]+=1
G4=gram_conv(reskernel*np.sqrt(D['t2_b4_validity']),H['C3'],.8)
sigma=np.sqrt(np.maximum(np.diag(G4),1e-10))
mu=(D['t2_b4_DC']+np.eye(96))@H['m3']+W['t2_b4_b']
source_gate=ndtr(mu/sigma)
U=R['factor_U']
proto_gate=ndtr(U[:,-1]/np.maximum(np.linalg.norm(U[:,:48],axis=1),1e-10))
correction=np.clip(source_gate[:,None]/proto_gate[None,:],.5,2.)
P=R['factor_P']*correction
A1=(B1*m4[None,:])@P
A2=(B2*m4[None,:])@P
# A fixed half-shrinkage of uncertain affine reference terms toward an equal-class prior.
b1=.5*(B1@m4)+W['t1_fc2_b']
b2=.5*(B2@m4)+W['t2_fc_b']
b1-=b1.mean();b2-=b2.mean()
b1-=A1.sum(1);b2-=A2.sum(1)
A1-=A1.mean(0,keepdims=True);A2-=A2.mean(0,keepdims=True)
b1-=b1.mean();b2-=b2.mean()

answer={k:T[k].copy() for k in T.files}
answer['c4_w']=R['c4_w'].copy();answer['c4_b']=R['c4_b'].copy()
F=np.zeros((48,16));f1b=np.zeros(48)
F[:10]=A1;f1b[:10]=b1
F[10:20]=A2;f1b[10:20]=b2
for k in range(8):
    F[20+k]=-A1[s1[k]];f1b[20+k]=-b1[s1[k]]
    F[28+k]=A1[s1[k]]-A2[s2[k]]
    f1b[28+k]=b1[s1[k]]-b2[s2[k]]
# All spatial locations have the same coefficient: these affine maps use global means.
answer['f1_w']=np.repeat((F/64)[:,:,None],64,axis=2).reshape(48,1024)
answer['f1_b']=f1b
alpha=float(norm.ppf(.7)/(10/np.sqrt(2*np.pi)))
f2=np.zeros((8,48))
f2[:,:20]=-alpha/2
for k in range(8):
    f2[k,s1[k]]+=1
    f2[k,20+k]-=1
    f2[k,28+k]-=1
answer['f2_w']=f2
answer['f2_b']=np.full(8,-1e-6)
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
np.savez('/work/answer.npz',**answer)
np.savez('/work/head_algebra.npz',A1=A1,A2=A2,b1=b1,b2=b2,alpha=alpha,
         aligned_head=J,source_gate=source_gate,prototype_gate=proto_gate)
print('threshold multiplier',alpha)
print('gate-correction ranges',np.quantile(correction,[0,.5,1]))
print('tensor count',len(answer),'parameter count',sum(a.size for a in answer.values()))
for k,a in answer.items():
    print(k,a.shape,str(a.dtype),'max_abs',float(np.max(np.abs(a))))
assert len(answer)==12 and sum(a.size for a in answer.values())==69336
assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in answer.values())

# Conservative absolute bounds over every permitted input, not evaluation at an input.
bound=np.full(3,100.)
for layer in range(1,5):
    a=answer[f'c{layer}_w'];b=answer[f'c{layer}_b']
    bound=1.01*(np.abs(a).sum((2,3))@bound+np.abs(b))
bound=np.repeat(bound,64)
bound=1.01*(np.abs(answer['f1_w'])@bound+np.abs(answer['f1_b']))
bound=1.01*(np.abs(answer['f2_w'])@bound+np.abs(answer['f2_b']))
print('conservative output absolute bounds for |input|<=100',bound)
json.dump({'method':'weight-only compressed T2 with shared-head T1 proxy',
           'alpha':alpha,'alignment_residuals':[err1,err2],
           'network_evaluations':0,'output_absolute_bounds':bound.tolist()},
          open('/work/design_summary.json','w'),indent=2)
