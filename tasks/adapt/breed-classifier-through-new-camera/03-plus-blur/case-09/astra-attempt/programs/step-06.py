# WHY: Derive a covariance-preserving affine inverse from camera-equation moments, without running a network.
import numpy as np
Z=np.load("/work/rgb_calibration.npz")
Cxx,Cyy,Cxy=Z["Cxx"],Z["Cyy"],Z["Cxy"]
def root(C,power):
    d,V=np.linalg.eigh(C)
    return (V*d**power)@V.T
Xhalf=root(Cxx,0.5)
Yinvhalf=root(Cyy,-0.5)
U,s,Vt=np.linalg.svd(Xhalf@Cxy@Yinvhalf)
B=Xhalf@U@Vt@Yinvhalf
d=-B@Z["my"]
E=Cxx+B@Cyy@B.T-Cxy@B.T-B@Cxy.T
print("moment-preserving RGB matrix:\n",B)
print("standardized RGB offset:",d)
print("covariance residual:",np.max(np.abs(B@Cyy@B.T-Cxx)))
print("camera-inverse RMS per channel:",np.sqrt(np.diag(E)))
np.savez("/work/final_calibration.npz",B=B,d=d,Cxx=Cxx,E=E)
