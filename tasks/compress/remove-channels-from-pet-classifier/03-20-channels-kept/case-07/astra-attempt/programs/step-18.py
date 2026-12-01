# WHY: Derive a downstream weight metric from classifier matrices and algebraic coefficient moments.
import numpy as np,sys
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
sys.path.insert(0,"/work")
from boundary_compression import BoundaryTensorCompression
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
B=np.load("/work/boundary_metrics.npz"); W=np.load("/work/source_weights.npz")
model=BoundaryTensorCompression(B["Cref"],Z["F"],Z["sig"],Z["mu"],
       B["Ccov"],B["Gphys"],B["delta"],np.ones((8,8))/64,Q=np.eye(128),
       degree=16,scales=(1.,),scaleweights=(1.,))
F=Z["F"]
location=F@model.msbar+W["fc1_b"]
cov=F@model.Kss@F.T
diag=np.maximum(np.diag(cov),1e-12)
corr=np.clip(cov/np.sqrt(np.outer(diag,diag)),-1,1)
nodes,weights=leggauss(64)
joint=np.zeros((128,128))
probs=[]
for spatialfactor in (.25,.5,1.):
    a=location/np.sqrt(diag*spatialfactor)
    p=ndtr(a);probs.append(p)
    J=np.outer(p,p)
    aa=a[:,None];bb=a[None,:]
    for node,weight in zip(nodes,weights):
        r=corr*(node+1)/2
        one=np.maximum(1-r*r,1e-12)
        density=np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*one))/(2*np.pi*np.sqrt(one))
        J+=weight*corr/2*density
    np.fill_diagonal(J,p)
    joint+=J/3
F2=W["fc2_w"].astype(float);F2-=F2.mean(0)
Qe=(F2.T@F2)*joint
Qe=(Qe+Qe.T)/2
Qe/=np.trace(Qe)/128
Q=.5*D["Q"]+.5*Qe
print("Coefficient-derived hidden location percentiles:",np.percentile(location,[0,10,50,90,100]))
print("Coefficient-derived hidden scale percentiles:",np.percentile(np.sqrt(diag*.5),[0,10,50,90,100]))
print("Derived diagonal gate factors:",np.percentile(np.mean(probs,axis=0),[0,10,50,90,100]))
print("Downstream metric eigenvalue range:",np.linalg.eigvalsh(Q)[[0,-1]])
print("Relative metric change:",np.linalg.norm(Q-D["Q"])/np.linalg.norm(D["Q"]))
np.savez("/work/downstream_metric.npz",Q=Q,Qe=Qe,gate_factors=np.mean(probs,axis=0))
