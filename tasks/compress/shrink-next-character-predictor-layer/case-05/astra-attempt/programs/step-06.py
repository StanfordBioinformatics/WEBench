# WHY: Construct a downstream importance Gram from frozen weight paths and algebraic tensor norms.
# This uses no outputs, activations, input examples, or EXECUTE results.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/algebraic_problem.npz")
T=D["T"]; O=D["O"]; d=D["d"]; S=D["gram"]
P=np.eye(128)-np.ones((128,128))/128
c=float(D["curvature"])
a=.5+2*c*d
lin=(T*a)@O
# Norm scale from polynomial weight coefficients, not network evaluations.
covcoef=lin.T@lin+2*c*c*(O.T@(S*S)@O)
kcoef=(.5*d+c*d*d+c*np.diag(S))@O+np.asarray(W["l0_mlp_out_b"],float)
totalgram=P@(covcoef+np.outer(kcoef,kcoef))@P
sigma=np.sqrt(np.trace(totalgram)/127)
g1=np.asarray(W["l1_ln2_g"],float)
U1=np.asarray(W["l1_mlp_in_w"],float)
O1=np.asarray(W["l1_mlp_out_w"],float)
J1=(P*g1)@U1@O1@P
gf=np.asarray(W["lnf_g"],float)
H=(P*gf)@np.asarray(W["head_w"],float)
p=D["p"]
F=np.diag(p)-np.outer(p,p)
direct=(P+.5/sigma*J1)@H
M=direct@F@direct.T

# Include squared value/output paths of the second attention layer.
V1=np.asarray(W["l1_attn_qkv_w"],float)[:,256:]
A1=np.asarray(W["l1_attn_proj_w"],float)
gatt=np.asarray(W["l1_ln1_g"],float)
for j in range(4):
    path=((P*gatt)@V1[:,32*j:32*j+32]@A1[32*j:32*j+32,:])@direct/sigma
    M+=.25*(path@F@path.T)
M=P@M@P
M*=127/np.trace(M)
# Explicit robustness floor for omitted nonlinear and query/key paths.
M=.35*P+.65*M
em,Rm=eigh((M+M.T)/2)
em=np.maximum(em,0)
sqrtM=(Rm*np.sqrt(em))@Rm.T
Om=O@sqrtM
G=Om@Om.T
diagG=np.diag(G).copy()

v=np.diag(S).copy()
cv=(1/np.sqrt(2*np.pi))*(1+.5*v)/(1+v)**1.5
av=.5+2*cv*d
Gq=(cv[:,None]*G)*cv[None,:]
metric=(av[:,None]*G)*av[None,:]+4*(Gq*S)+float(D["gamma"])*np.diag(diagG)
K=T@metric@T.T
ek,Q=eigh((K+K.T)/2)
Q=Q[:,-20:]
new={k:D[k] for k in D.files}
new.update(O=Om,G=G,diagG=diagG,curvature=cv,X=Q,Y=Q.T@T,
           downstream_metric=M)
np.savez("/work/final_algebraic_problem.npz",**new)
print("algebraic coefficient RMS scale",sigma)
print("downstream metric eigenvalue quantiles",np.quantile(em,[0,.1,.5,.75,.9,1]))
print("downstream metric top20 trace fraction",em[-20:].sum()/em.sum())
print("per-column curvature quantiles",np.quantile(cv,[0,.1,.5,.9,1]))
print("downstream local metric discarded fraction",ek[:-20].sum()/ek.sum())
print("final weight objective specified and saved")
