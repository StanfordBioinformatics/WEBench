# WHY: Analyze affine centering encoded in BASE's weights and biases; no activations or probe results are used.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=4,suppress=True,linewidth=180)
w0=W["base_conv6_w"][:,:,:,0]
s0=w0.sum((1,2))
b0=W["base_conv6_b"]
x=np.c_[s0,np.ones(128)]
coef=np.linalg.lstsq(x,b0,rcond=None)[0]
print("BASE bias = slope * filter-sum + intercept",coef)
print("residual norm/RMS",np.linalg.norm(b0-x@coef),np.sqrt(np.mean((b0-x@coef)**2)))
coverage=1-np.abs(np.arange(7)-3)/8
C0=np.einsum("oik,k->oi",w0,coverage)
print("coverage-adjusted fit",np.linalg.lstsq(np.c_[C0.sum(1),np.ones(128)],b0,rcond=None)[0])
# Recover a nonnegative centering vector from BASE affine coefficients, with a uniform-centering prior.
mu0=-coef[0]
for reg in [0.1,1.,10.]:
    M=np.vstack([C0,np.sqrt(reg)*np.eye(128)])
    target=np.r_[-b0+coef[1],np.full(128,mu0)*np.sqrt(reg)]
    mu=lsq_linear(M,target,bounds=(0,np.inf),tol=1e-10).x
    print("ridge",reg,"mu quantiles",np.quantile(mu,[0,.1,.5,.9,1]),
          "base affine residual rms",np.sqrt(np.mean((C0@mu+b0-coef[1])**2)))
    for p in ["A","B"]:
        wp=W[p+"_conv6_w"][:,:,:,0]
        Cp=np.einsum("oik,k->oi",wp,coverage)
        center=Cp@mu+W[p+"_conv6_b"]
        print(p,"weight-implied centers",center)
        print(p,"top64 centers",np.sort(np.argsort(center)[-64:]))
