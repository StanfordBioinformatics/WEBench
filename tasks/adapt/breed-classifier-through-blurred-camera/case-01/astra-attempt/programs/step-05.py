# WHY: Use relationships among folded convolution weights and biases to inspect normalization scales.
# These calculations use weight coefficients only, not network evaluations or activation samples.
import numpy as np, sys
sys.path.insert(0,"/work")
from operator_design import coefficient_projection
z=np.load("/work/source_weights.npz"); k=z["conv1_w"]; b=z["conv1_b"]
vy=np.array([31/32,1,1]); vx=np.array([31/32,31/32,1,1,31/32])
d=np.einsum("oiyx,y,x->oi",k,vy,vx)
A=np.column_stack([d,np.ones(32)])
coef=np.linalg.lstsq(A,b,rcond=None)[0]
res=b-A@coef
print("inferred mean RGB standardized:",-coef[:3],"common folded beta:",coef[3],
      "bias residual RMS:",np.sqrt(np.mean(res**2)))
print("bias residuals:",np.round(res,3))
print("spatial-energy dispersion (CV) of folded kernels; lower suggests more nearly equal normalization:")
for alpha in [2.,2.5,3.,3.5,4.]:
    T,G,H,Q,S,f=coefficient_projection(z["cam_blur"],alpha=alpha,N=192)
    a=k.reshape(32,3,15)
    ec=np.einsum("oia,ab,oib->o",a,Q,a)
    al=a.sum(1)
    el=np.einsum("oa,ab,ob->o",al,Q,al)
    for rho in [0.,.5,.8,.9,.95,.98]:
        E=(1-rho)*ec+rho*el
        print("alpha",alpha,"rho",rho,"mean",round(float(E.mean()),4),
              "CV",round(float(E.std()/E.mean()),4),
              "log SD",round(float(np.log(E).std()),4))
