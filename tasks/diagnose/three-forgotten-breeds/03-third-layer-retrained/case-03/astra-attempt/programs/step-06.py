# WHY: Measure conv3 filter thresholds and norms along weight-derived class directions.
import numpy as np
from scipy.stats import rankdata
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
A=w["conv3_w"].reshape(96,-1)
B4,B5,B6=a["B4"],a["B5"],a["B6"]
F1,F2=w["fc1_w"],w["fc2_w"]
norm=np.linalg.norm(A,axis=1)
mean=A.mean(1)
bias=w["conv3_b"]
print("conv3 correlations (bias,mean,norm)")
print(np.corrcoef([bias,mean,norm]))
print("Largest negative row sums:",np.argsort(mean)[:20])
print("Most negative bias/norm:",np.argsort(bias/norm)[:20])
dirs={}
# Signed path, and rectified reverse weight directions (not forward activations).
for g in [.25,.5,1.]:
    dirs[f"linear{g}"]=(F2-F2.mean(0))@F1@B6@B5@(np.eye(96)+g*B4)
    D=np.maximum(F2,0)
    for M in [F1,B6,B5,np.eye(96)+g*B4]:
        D=np.maximum(D@M,0)
    dirs[f"reversepos{g}"]=D
# Positive path transport with row-normalized magnitudes.
for power in [1.,2.]:
    D=np.maximum(F2,0)**power
    D/=D.sum(1,keepdims=True)
    for M in [F1,B6,B5,np.eye(96)+.5*B4]:
        P=np.maximum(M,0)**power
        P/=P.sum(1,keepdims=True)+1e-12
        D=D@P
    dirs[f"transport{power}"]=D
# Algebraic standardized threshold proxies for a range of nonnegative feature scales.
features=np.stack([mean, bias, norm, bias/norm, mean/norm],1)
for key,D in dirs.items():
    D=D-D.mean(0,keepdims=True)
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-12
    M=D@features
    print(key,"columns mean,bias,norm,bias/norm,mean/norm")
    print(np.round(M,4))
np.savez("/work/directions.npz",**dirs)
