# WHY: Build the second layer by contracting source kernels with the filter
# reconstruction map, then apply an explicitly specified norm/offset-preserving
# two-hinge approximation. No behavioral fitting or input evaluation occurs.
import numpy as np
import sys
from scipy.optimize import brentq
sys.path.insert(0,"/work")
from moment_helpers import rect_mom,cov_rect
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
f=np.load("/work/folding.npz")
e=np.load("/work/patch_embedding.npz")
met=np.load("/work/input_metric.npz")
channels=e["channels"]
scale=f["s1"][channels]/met["sigma"][channels]
E=e["E"]*scale[:,None]
H=e["H"]/scale[None,:]
mut=c["mu1"][channels]
P0=c["beta1"][channels]-E@np.repeat(c["input_mean"],64)
Ctt=cov_rect(E@met["C"]@E.T,c["beta1"][channels])
fy=np.array([.9375,.9375,1,1,.9375])
fx=np.array([.9375,1,1])
K=w["conv2_w"]*fy[None,None,:,None]*fx[None,None,None,:]
A=K.reshape(64,-1)@H
vr=np.einsum("ij,jk,ik->i",A,Ctt,A)
target=f["s2"]**2
gain=np.minimum(1,np.sqrt(target/np.maximum(vr,1e-15)))
A*=gain[:,None]
vr*=gain**2
sd=np.sqrt(vr)
b=c["beta2"]
delta=[]
for bb,ss,mm in zip(b,sd,c["mu2"]):
    fn=lambda d:.5*(rect_mom(bb+d,ss)[0]+rect_mom(bb-d,ss)[0])-mm
    delta.append(0. if fn(0)>=-1e-12 else brentq(fn,0,20))
delta=np.array(delta)
M=np.vstack([A,A])
m=np.r_[b-delta-A@mut,b+delta-A@mut]
P=np.tile(P0,(64,1))
print("retained norm fraction",np.round(np.quantile(vr/target,[0,.1,.5,.9,1]),4))
print("norm gains",np.round(np.quantile(gain,[0,.1,.5,.9,1]),4))
print("smoothing offsets",np.round(np.quantile(delta,[0,.1,.5,.9,1]),4))
print("M and m norms",np.linalg.norm(M),np.linalg.norm(m))
np.savez("/work/patch_front.npz",E=E,P=P,M=M,m=m,A=A,delta=delta)
