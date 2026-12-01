# WHY: Normalize the source's power-of-two rescalings and bound the proposed counter transfer function; no sequence is evaluated.
import numpy as np
from scipy.optimize import minimize_scalar
S = np.load("/work/source_copy.npz")
A = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
scale = np.ones(52)
scale[A] = 2*np.abs(S["U"][A,0])
other = {
    2:.125,36:.0625,
    33:.0625,12:2,27:16,21:2,
    11:8,7:.25,48:.0625,30:.25,47:4,19:.25,50:16,18:16,
    20:.0625,14:.5,0:2,24:.125,46:.25,10:8,34:.0625,25:8,
    3:.5,39:16,
    32:2,13:.5,1:4,35:.5,
    15:.25,43:4,38:8,51:16,
    8:16,9:1,29:.0625,17:.125
}
for i,v in other.items(): scale[i]=v
Nw=S["W"]*scale[None,:]/scale[:,None]
Nu=S["U"]/scale[:,None]
Nb=S["b"]/scale
Nv=S["V"]*scale[None,:]
np.savez("/work/normalized.npz", W=Nw,U=Nu,b=Nb,V=Nv,c=S["c"],scale=scale)
for i in A+[2,36,33,12,27,21,3,39,32,13,1,35,15,43,38,51,8,9,29,17]:
    print(i, "U",Nu[i].tolist(),"b",Nb[i],
          "W",[(int(j),Nw[i,j]) for j in np.flatnonzero(Nw[i])],
          "V",Nv[:,i].tolist())
s=0.00016
K=96.
# Taylor bound for F(u)=4*tanh(s*u)/(3*s)-tanh(2*s*u)/(6*s).
# On |u| <= 140 the alternating tanh series gives |F(u)-u| <= (8/15)*s^4*|u|^5.
for M in [139,69]:
    R=M+1
    bound=4096*(8/15)*s**4*R**5
    print("modulus",M,"4096-step distortion bound",bound,
          "minimum pulse logit",K*(.5-bound))
print("largest counter gate coefficient", K*4/(3*s))
print("sig(-40)",(1+np.tanh(-20.))/2,"tanh(20)",np.tanh(20.))
