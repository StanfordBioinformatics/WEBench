# WHY: Derive a positive spatial/color metric from weight norms and inspect folded-bias relationships, without evaluating any input.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_arrays.npz")
w=D["conv1_w"].reshape(32,45)
dc=D["conv1_w"].sum((2,3))
mu_beta=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),D["conv1_b"],rcond=None)[0]
S2=D["conv2_w"].sum((2,3))
z=-S2.sum(1)
coef=np.linalg.lstsq(np.column_stack([z,np.ones(64)]),D["conv2_b"],rcond=None)[0]
print("Scalar folded-bias relation, layer 2:",coef,
      "rms",np.sqrt(np.mean((D["conv2_b"]-np.column_stack([z,np.ones(64)])@coef)**2)))
print("Bias-derived centre:",mu_beta[:3],"common residual",mu_beta[3])
coords=np.array([(h,j) for h in range(3) for j in range(5)])
r2=np.sum((coords[:,None]-coords[None,:])**2,axis=-1)
scales=np.array([0.,.6,1.3,2.7,6.,1000.])
Ccolors=[np.ones((3,3)),np.eye(3)-np.ones((3,3))/3]
basis=[]
names=[]
for ci,C in enumerate(Ccolors):
    for s in scales:
        T=np.eye(15) if s==0 else np.exp(-r2/(2*s*s))
        basis.append(np.kron(C,T))
        names.append(("luminance" if ci==0 else "chroma",float(s)))
Q=np.array([np.einsum("oi,ij,oj->o",w,B,w) for B in basis]).T
coef_cov,res=nnls(Q,np.ones(32))
print("Equal-norm metric coefficients:")
for n,c in zip(names,coef_cov):
    print(n,round(float(c),6))
print("Metric norm-squared values:",np.round(Q@coef_cov,3))
print("Metric residual rms",res/np.sqrt(32))
C=sum(c*B for c,B in zip(coef_cov,basis))
print("Pixel color covariance:\n",C[np.ix_([0,15,30],[0,15,30])])
print("Nearest-neighbor correlation:",C[0,1]/C[0,0])
np.savez("/work/weight_metric.npz",mean=mu_beta[:3],beta_mean=mu_beta[3],
         scales=scales,coefficients=coef_cov,basis=np.array(basis),
         metric=C,norms=Q@coef_cov,bias2_scalar=coef)
