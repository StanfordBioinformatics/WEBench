# WHY: Quantify calibration uncertainty in weight directions and derive analytic tanh-noise correction factors.
import numpy as np
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source.npz")
p=np.load("/work/calibration_moments.npz")
W1=s["W1"]; W2=s["W2"]; b=s["b1"]; R=p["R"]
Q=W1@W1.T
Qnoise=W1@R@W1.T
Qshared=Q-Qnoise
k=np.pi/2
den=np.sqrt(1+k*np.diag(Q))
threshold=np.sqrt(k)*b/den
r_total=k*Q/np.outer(den,den)
r_shared=k*Qshared/np.outer(den,den)

# For tanh(t) approximated by erf(sqrt(pi)*t/2), the covariance of
# unexplained hidden variation is a difference of bivariate-normal CDFs.
# Integrate the CDF's analytic correlation derivative, not network activations.
nodes,weights=leggauss(48)
mid=(r_total+r_shared)/2
half=(r_total-r_shared)/2
rho=mid[:,:,None]+half[:,:,None]*nodes
a=threshold[:,None,None]; bb=threshold[None,:,None]
integrand=np.exp(-(a*a-2*rho*a*bb+bb*bb)/(2*(1-rho*rho)))/(2*np.pi*np.sqrt(1-rho*rho))
Hnoise=4*half*np.sum(integrand*weights,axis=2)
Hnoise=(Hnoise+Hnoise.T)/2
v1=np.diag(Qnoise)
v2=np.diag(W2@Hnoise@W2.T)
scale1=1/np.sqrt(1+k*v1)
scale2=1/np.sqrt(1+k*np.maximum(v2,0))

np.set_printoptions(precision=4,suppress=True)
print("first-layer total variances",np.diag(Q))
print("first-layer unexplained fractions",v1/np.diag(Q))
print("first-layer scaling",scale1)
print("unexplained hidden covariance eigenvalue range",np.linalg.eigvalsh(Hnoise)[[0,-1]])
print("second-layer uncertainty variances",v2)
print("second-layer scaling range",scale2.min(),scale2.max())
np.savez("/work/uncertainty_correction.npz",scale1=scale1,scale2=scale2,Hnoise=Hnoise,v1=v1,v2=v2)
