# WHY: Analyze the known scalar response curve using closed-form bounded moments; no input examples or network evaluations.
import numpy as np
from scipy.special import hyp2f1
d=np.load("/work/inverse_design.npz")
sp=np.load("/work/spectral_design.npz")
A=d["A"]; mu=d["mean"]; slope=d["slope"]
rho=sp["theta"][1]
Ccol=d["Ccol"]
# Recover blurred marginal variance from the interior central-tap covariance.
# For scalar response diagnostics use the same finite-image averaged variance as before.
from scipy.ndimage import convolve1d
P=sp["power"]
c=np.fft.ifft2(P).real
# The previous scalar parameters are also determined by the reported u variance;
# compute the exact finite-image diagonal blur variance without a full covariance matrix.
blur=np.asarray(W["cam_blur"])
indices=np.arange(64)
off=np.arange(-5,6)
ref=indices[:,None]+off
ref=np.where(ref<0,-ref,ref)
ref=np.where(ref>63,126-ref,ref)
variance=0.
for a in range(11):
    for b in range(11):
        dy=ref[:,a]-ref[:,b]
        for e in range(11):
            for f in range(11):
                dx=ref[:,e]-ref[:,f]
                variance+=blur[a]*blur[b]*blur[e]*blur[f]*np.mean(c[dy[:,None]%128,dx[None,:]%128])
umean=.5+(A@mu)/4
uvar=variance*np.diag(A@Ccol@A.T)/16
r=A.sum(1); lo=(1-r)/2; hi=(1+r)/2
m=(umean-lo)/(hi-lo); v=uvar/(hi-lo)**2
kap=m*(1-m)/v-1; aa=m*kap
gamma=np.asarray(W["cam_gamma"])
def moment(q):
    return (2*lo)**q*hyp2f1(-q,aa,kap,-(hi-lo)/lo)
Ey=2*(moment(gamma)-1)
var_y=4*(moment(2*gamma)-moment(gamma)**2)
var_z=16*uvar
cov_zy=4*(moment(gamma+1)-2*umean*moment(gamma))
forward_gain=cov_zy/var_z
print("inverse-slope times forward first-moment gain",slope*forward_gain)
print("inverse forward-component slopes",1/forward_gain)
residual=slope**2*var_y+var_z-2*slope*cov_zy
print("scalar radiometric error variance / sensor-signal variance",residual/var_z)
print("same-layer kernel norms, source / compensated (before color inverse)")
print(np.column_stack((np.linalg.norm(d["K"],axis=1),np.linalg.norm(d["Lmatched"],axis=1))))
