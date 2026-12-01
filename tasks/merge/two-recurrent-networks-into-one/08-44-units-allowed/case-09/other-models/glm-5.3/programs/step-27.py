# WHY: Definitive convention check: recompute the full 64-unit GRU update from the weights and
# the measured h_{t-1} and compare with the measured h_t, testing several convention variants
# (PyTorch h=(1-z)n+z h_prev; flipped; n using h_t). Also test the zero-input fixed point.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
X = np.load("/work/inputs.npy")
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
src="A"
Wih,Whh,bih,bhh,V,c=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"],D[f"{src}_c"]
h=d1[f"{src}__state"]  # [7,256,64]
hp=np.concatenate([np.zeros((7,1,64)),h[:,:-1,:]],axis=1)
bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
def update(hprev, x):
    r=sig(x@Wih[:H].T+bih[:H]+hprev@Whh[:H].T+bhh[:H])
    z=sig(x@Wih[H:2*H].T+bih[H:2*H]+hprev@Whh[H:2*H].T+bhh[H:2*H])
    n=np.tanh(x@Wih[2*H:].T+bih[2*H:]+r*(hprev@Whh[2*H:].T+bhh[2*H:]))
    return (1-z)*n+z*hprev, r,z,n
pred,rz,zz,nn=update(hp, X)
err=h-pred
print("PyTorch convention: max abs err:", np.abs(err).max(), " std:", err.std())
# flipped
pred2=zz*nn+(1-zz)*hp
print("flipped z: max abs err:", np.abs(h-pred2).max())
# per-unit residual analysis (PyTorch conv)
res=np.abs(err).max(axis=(0,1))
print("per-unit max err (PyTorch conv) backbone:", np.round(res[bb],6))
print("per-unit max err core:", np.round(res[np.setdiff1d(np.arange(64),bb)],6))
# zero-input fixed point check
hfp=h[5]  # zero-input sequence
print("zero-input: measured h[5,-1] backbone:", np.round(hfp[-1][bb],6))
# solve fixed point for backbone under x=0
from scipy.optimize import root
rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
G=Whh[2*H:][np.ix_(bb,bb)]; bin_=bih[2*H:][bb]; bhn=bhh[2*H:][bb]
def F(u):
    pre=bin_+rho*(G@u+bhn)
    return (1-zeta)*np.tanh(pre)+zeta*u-u
sol=root(lambda u: F(u), np.zeros(len(bb)))
print("fixed point solved:", sol.success, " vs measured last step:", np.abs(sol.x-hfp[-1][bb]).max())
print("  ||sol.x||=",np.linalg.norm(sol.x), " ||measured||=",np.linalg.norm(hfp[-1][bb]))
# check the update on the zero-input sequence step by step (backbone only)
hh=np.zeros(len(bb)); maxerr=0
for t in range(256):
    pre=bin_+rho*(G@hh+bhn)
    hh=(1-zeta)*np.tanh(pre)+zeta*hh
    maxerr=max(maxerr,np.abs(hh-hfp[t][bb]).max())
print("zero-input backbone recursion max err:", maxerr)
# maybe the pulse channels matter? check the input file seq 5 is really all zero
print("X[5] max abs:", np.abs(X[5]).max())
