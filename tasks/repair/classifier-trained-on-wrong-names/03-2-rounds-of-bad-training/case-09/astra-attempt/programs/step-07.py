# WHY: Construct the repair from weight-only latent-factor statistics and known relabelling contrasts.
import numpy as np, json
from pathlib import Path
D=np.load('/work/original.npz')
A=D['fc1_w'].astype(np.float64); a=D['fc1_b'].astype(np.float64)
B=D['fc2_w'].astype(np.float64); b=D['fc2_b'].astype(np.float64)
groups=[[0,5,10,7],[1,4,6,9],[2,3,8,11]]
don=np.array([0,1,2,3,4,5,6,8,10]); tar=np.array([7,9,11])

# Input-side drift template: mostly uniform, with a conservatively shrunk
# component aligned with the unchanged final convolution's bias vector.
m=A.mean(1); mc=m-m.mean()
coeff=mc@A/(mc@mc)
z6=(D['conv6_b']-D['conv6_b'].mean())/D['conv6_b'].std()
template_slope=float(z6@(coeff-1)/128)
d=1+0.5*template_slope*z6
assert np.all(d>0)
t=(A-A.mean(0))@d/(d@d)
q=B[tar].mean(0)-B[don].mean(0)
Z=np.array([t,a-a.mean(),q-q.mean()])
S=Z@Z.T/128

# Three-indicator, one-factor covariance model. All observations here are
# supplied weight statistics, not examples or activations.
latent_var=S[0,1]*S[0,2]/S[1,2]
loads=np.array([1., S[0,1]/latent_var, S[0,2]/latent_var])
noise_var=np.diag(S)-latent_var*loads**2
assert latent_var>0 and np.all(noise_var>0)
posterior_var=1/(1/latent_var+np.sum(loads**2/noise_var))
factor_coeff=posterior_var*loads/noise_var
drift=factor_coeff@Z
assert abs(drift.mean())<1e-12

# A rank-one affine-layer edit.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-drift
V1[:128,0]=d
V1[128,0]=loads[1]

# Orthogonal target-versus-donor contrasts, one for each known group.
M=np.zeros((3,12))
for k,g in enumerate(groups):
    M[k,g[:3]]=-1/np.sqrt(12)
    M[k,g[3]]=3/np.sqrt(12)
s=M.T@(M@B.mean(1))
weight_gap=float(B[tar].mean()-B[don].mean())
bias_gap=float(b[tar].mean()-b[don].mean())
bias_ratio=bias_gap/weight_gap
assert 0<bias_ratio<3
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-s
V2[:128,0]=1
V2[128,0]=bias_ratio

np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

Ar=np.c_[A,a]+U1@V1.T
Br=np.c_[B,b]+U2@V2.T
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("template slope before 50% shrinkage",template_slope)
print("factor variance, loadings, noise variances",latent_var,loads,noise_var)
print("posterior factor coefficients",factor_coeff)
print("output bias/weight correction ratio",bias_ratio)
print("edit Frobenius norms",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("fc1 rowmean sd before/after",m.std(),Ar[:,:128].mean(1).std())
print("fc1 bias sd before/after",a.std(),Ar[:,-1].std())
print("fc1 template projection / output-contrast correlation before/after",
      np.corrcoef(t,q)[0,1],
      np.corrcoef((Ar[:,:128]-Ar[:,:128].mean(0))@d/(d@d),q)[0,1])
print("fc2 group target-donor mean contrasts before/after",M@B.mean(1),M@Br[:,:128].mean(1))
for g in groups:
    assert np.max(np.abs((Br[g[0]]-Br[g[1]])-(np.c_[B,b][g[0]]-np.c_[B,b][g[1]])))<1e-12
    assert np.max(np.abs(Br[g].mean(0)-np.c_[B,b][g].mean(0)))<1e-12
print("group centroids and donor contrasts preserved to <1e-12")
print("submission keys/shapes/dtypes/finite",[(k,v.shape,str(v.dtype),bool(np.isfinite(v).all())) for k,v in np.load('/work/answer.npz').items()])
Path('/work/design.json').write_text(json.dumps({
    "method":"weight-only shared-drift factor removal and within-group mean-shift correction",
    "template_slope":template_slope,
    "template_shrinkage":0.5,
    "latent_variance":float(latent_var),
    "factor_loadings":loads.tolist(),
    "factor_coefficients":factor_coeff.tolist(),
    "output_bias_ratio":bias_ratio,
    "executions":0,
    "uncertainty":"No photographs or behavioral validation; the factor model and mean-balance assumptions are approximate."
},indent=2))
