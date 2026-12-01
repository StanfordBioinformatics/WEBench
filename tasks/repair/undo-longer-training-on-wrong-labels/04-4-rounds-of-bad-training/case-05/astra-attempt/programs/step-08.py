# WHY: Construct the stated weight-only repair and factor it into the required rank-12 format.
import numpy as np
from scipy.linalg import helmert, null_space

D=np.load('/work/original.npz')
A=D['fc1_w'].copy(); a=D['fc1_b'].copy()
B=D['fc2_w'].copy(); b=D['fc2_b'].copy()
O=np.array([0,1,5,6])
Sd=np.array([4,7,8]); Sc=np.array([2,3,9])
S=np.r_[Sc,Sd]; T=np.array([10,11])
groups=[O,np.r_[Sd,10],np.r_[Sc,11]]

# Positive-tail calibration of rows whose gradients had only the suppressing sign.
quantiles=np.linspace(.8,.95,31)
tails=np.quantile(B,quantiles,axis=1).mean(0)
reference=tails[O].mean()
Br=B.copy()
Br[S]+=(reference-tails[S])[:,None]

# Undo contraction toward a broad positive readout in the two receiving rows.
reference_mean=B[O].mean()
reference_std=B[O].std(1).mean()
for t in T:
    restored=(B[t]-B[t].mean())*(reference_std/B[t].std())+reference_mean
    Br[t]=np.minimum(restored,B[t])

# Estimate the broad first-layer offset from cross-layer weight alignment.
Qreg=np.column_stack([np.ones(128),B.T])
coeff=np.linalg.lstsq(Qreg,A.mean(1),rcond=None)[0][1:]
healthy_coeff=coeff.copy()
neutral=coeff[O].mean()
for group in [Sd,Sc]:
    healthy_coeff[group]+=neutral-coeff[group].mean()
healthy_coeff[T]=neutral
offset=B.T@coeff-Br.T@healthy_coeff

# Bias is another incoming coordinate; shrink its measured offset multiplier
# toward one because its random-initialization component is relatively large.
bias_slope=np.cov(a,offset,ddof=1)[0,1]/np.var(offset,ddof=1)
bias_multiplier=1+0.5*(np.clip(bias_slope,1.,2.)-1)
Ar=A-offset[:,None]
ar=a-bias_multiplier*offset

# Output-bias drift follows the row-mean drift, with a larger multiplier for
# the always-present bias coordinate. Shrink the weight-only estimate toward 2.
row_edit=(Br-B).mean(1)
bias_ratio=-np.cov(b,row_edit,ddof=1)[0,1]/np.var(row_edit,ddof=1)
output_bias_multiplier=0.5*(2.+np.clip(bias_ratio,1.,3.))
br=b+output_bias_multiplier*row_edit

# Measure conditional contrast strengths using weight-space projections.
contrasts=[]
strength=[]
Acenter=Ar-Ar.mean(1,keepdims=True)
for G in groups:
    C=np.zeros((3,12)); C[:,G]=helmert(4)
    contrasts.append(C)
    nuisance=Br.T@null_space(C)
    qn,_=np.linalg.qr(nuisance,mode='reduced')
    L=Br.T@C.T
    L-=qn@(qn.T@L)
    qc,_=np.linalg.qr(L,mode='reduced')
    strength.append(np.linalg.norm(qc.T@Acenter)/np.sqrt(3))
strength=np.array(strength)
gain=np.clip(0.5*(strength[0]/np.sqrt(np.mean(strength[1:]**2))-1),0.,.15)

# The contrast edit is orthogonal to all unaffected rows and both group means.
nuisance=np.column_stack([Br[O].T,Br[groups[1]].mean(0),Br[groups[2]].mean(0)])
qn,_=np.linalg.qr(nuisance,mode='reduced')
L=Br.T@np.concatenate(contrasts[1:],axis=0).T
L-=qn@(qn.T@L)
qc,_=np.linalg.qr(L,mode='reduced')
contrast_right=qc.T@Acenter

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-offset
V1[0,:128]=1.
V1[0,128]=bias_multiplier
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Br-B,br-b]).astype(np.float64)
np.savez('/work/broad_only.npz',U1=U1,V1=V1,U2=U2,V2=V2)

U1[:,1:7]=gain*qc
V1[1:7,:128]=contrast_right
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

# Algebraic and schema diagnostics only: no network is run.
delta1=U1@V1
delta2=U2@V2
contrast_delta=gain*qc@contrast_right
print("suppressed-row shifts",dict(zip(S,reference-tails[S])))
print("target mean changes",row_edit[T])
print("first-layer bias slope/multiplier",bias_slope,bias_multiplier)
print("output-bias ratio/multiplier",bias_ratio,output_bias_multiplier)
print("conditional contrast strengths",strength,"contrast gain",gain)
print("fc1 broad/contrast edit norms",np.linalg.norm(offset)*np.sqrt(128),np.linalg.norm(contrast_delta))
print("unaffected contrast-path residual",np.linalg.norm(Br[O]@contrast_delta))
print("coarse contrast-path residual",np.linalg.norm(nuisance.T@contrast_delta))
print("unaffected output-weight edit norm",np.linalg.norm(delta2[O]))
print("edit ranks",np.linalg.matrix_rank(delta1),np.linalg.matrix_rank(delta2))
for k,v in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    print(k,v.shape,v.dtype,"finite",np.isfinite(v).all(),"maxabs",np.abs(v).max())
assert np.allclose(A+delta1[:,:128],Ar+contrast_delta,atol=1e-12)
assert np.allclose(a+delta1[:,128],ar,atol=1e-12)
assert np.allclose(B+delta2[:,:128],Br,atol=1e-12)
assert np.allclose(b+delta2[:,128],br,atol=1e-12)
