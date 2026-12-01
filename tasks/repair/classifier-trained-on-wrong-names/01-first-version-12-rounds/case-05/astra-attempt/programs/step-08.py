# WHY: Compare status-only and all-row nuisance removal using weight alignment and inspect per-row drift coefficients.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
geo=np.load("/work/geometry.npz"); pri=np.load("/work/conditional_prior.npz")
C=geo["C"]; y=geo["y"]; G=geo["G"]
e=np.ones(128)/np.sqrt(128)
shift=pri["shift_4"]; shrink=float(pri["shrink_4"])
An=A-shrink*np.outer(shift,e)
N=np.array([B.mean(0),shift]).T
Pn=N@np.linalg.pinv(N)
coef=B@np.linalg.pinv(N).T
print("per-class nuisance coefficients (output mean, incoming shift)\n",coef)
print("fc2 bias",W["fc2_b"])
print("bias/correlation with nuisance coefficients\n",np.corrcoef(np.c_[W["fc2_b"],coef].T))
print("class-contrast removed component row norms",np.linalg.norm(C@Pn,axis=1))
print("class-contrast original row norms",np.linalg.norm(C,axis=1))
off=~np.eye(128,dtype=bool)
def corr(X,Y):
    return np.corrcoef(X[off],Y[off])[0,1]
# Remove the incoming constant direction when assessing discriminative weight geometry.
H=An-np.outer(An@e,e)
GG=An@An.T
HH=H@H.T
q=pri["q_4"]
print("candidate gamma, B norm, cross-layer correlations raw/mean-removed, class row norms")
for gamma in [0,.25,.5,.75,1]:
    Bn=C-gamma*C@Pn+np.outer(y,q)
    print(gamma,np.linalg.norm(Bn),corr(Bn.T@Bn,GG),corr(Bn.T@Bn,HH),np.linalg.norm(Bn,axis=1))
    print("  incoming-linear-weight means", (Bn@An).mean(1))
# Also inspect the common output-mean direction's overlap with the frozen-covariance reconstruction.
mu=B.mean(0)
print("mu incoming gain before/after",np.linalg.norm(mu@A)/np.linalg.norm(mu),np.linalg.norm(mu@An)/np.linalg.norm(mu))
print("conditional edit versus fc1 biases correlation",np.corrcoef(shift,W["fc1_b"])[0,1])
