# WHY: Integrate only the camera response equations to obtain an affine RGB calibration.
import numpy as np
from scipy.special import roots_legendre
A=np.load("/work/source_arrays.npz")
Z=np.load("/work/analytic_design.npz")
M=A["cam_gain"][0]*A["cam_mix"]
gamma=A["cam_gamma"]
z,q=roots_legendre(20)
t=(z+1)/2
q=q/2
# Bounded color-domain integration: b_c = 0.75*t_common + 0.25*t_c.
# This fixed measure has mean 0.5 and RGB correlation 0.9.
coords=np.meshgrid(t,t,t,t,indexing="ij")
weights=np.prod(np.stack(np.meshgrid(q,q,q,q,indexing="ij")),axis=0).ravel()
b=0.75*coords[0].ravel()[:,None]+0.25*np.stack(
    [coords[i].ravel() for i in range(1,4)],axis=1)
xb=4*b-2
u=0.5+(b-0.5)@M.T
xy=2*((2*u)**gamma-1)
mx=weights@xb
my=weights@xy
Cxx=(xb-mx).T@(weights[:,None]*(xb-mx))
Cyy=(xy-my).T@(weights[:,None]*(xy-my))
Cxy=(xb-mx).T@(weights[:,None]*(xy-my))
B=np.linalg.solve(Cyy,Cxy.T).T
d=mx-B@my
print("RGB affine inverse:\n",B)
print("RGB standardized offset:",d)
print("calibration-domain RGB covariance:\n",Cxx)
for name,Bi,di in [("channelwise inverse",Z["B"],Z["d"]),
                   ("joint RGB inverse",B,d)]:
    # These are camera-equation residuals, not network outputs or activations.
    residual=xb-(xy@Bi.T+di)
    E=residual.T@(weights[:,None]*residual)
    print(name,"camera-inverse RMS per RGB channel",np.sqrt(np.diag(E)))
    print(name,"camera-inverse residual covariance:\n",E)
print("local inverse-Jacobian composition:\n",B@np.diag(gamma)@M)
np.savez("/work/rgb_calibration.npz",B=B,d=d,Cxx=Cxx,Cyy=Cyy,Cxy=Cxy,my=my)
