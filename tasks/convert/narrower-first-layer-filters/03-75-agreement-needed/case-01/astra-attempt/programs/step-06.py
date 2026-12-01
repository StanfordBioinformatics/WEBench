# WHY: Optimize a quadratic objective between weight tensors under fixed sum and norm constraints, then write the submission.
import numpy as np
from scipy.linalg import null_space, block_diag
from scipy.optimize import brentq
import json
D=np.load("/work/source_weights.npz")
M=np.load("/work/coefficient_metrics.npz")
w=D["conv1_w"]
S=M["S"]; C=M["C"]; keep=M["keep"]
Qd=M["Qdiag"]; Qf=M["Qfull"]
lam=.25
Q=(1-lam)*Qd+lam*Qf
ix=(np.arange(32)[:,None]*15+keep).ravel()
S9=S[np.ix_(keep,keep)]
dc=w.sum(axis=(2,3))
h=M["h"]
e,U=np.linalg.eigh(C)
Ch=(U*np.sqrt(e))@U.T
Chi=(U*(1/np.sqrt(e)))@U.T
Z0=null_space(np.ones((1,9)))
e,U=np.linalg.eigh(Z0.T@S9@Z0)
R=Z0@((U*(1/np.sqrt(e)))@U.T)
P=block_diag(*([R]*32))
center=h[None,:,None]*dc[:,None,:]
cw=(center@Ch).reshape(288,3)
B=w.transpose(0,2,3,1).reshape(480,3)
Bw=B@Ch
Q9=Q[np.ix_(ix,ix)]
A=P.T@Q9@P
A=(A+A.T)/2
F=P.T@(Q[np.ix_(ix,np.arange(480))]@Bw-Q9@cw)
radius2=M["oldnorm"]-M["centernorm"]
radius=np.sqrt(radius2)
initial=np.load("/work/projection_0.25.npz")["conv1_w"]
X0=initial.reshape(32,3,9).transpose(0,2,1)@Ch
Z=np.einsum("pa,pq,oqc->oac",R,S9,X0-center@Ch).reshape(256,3)
eig=[]
for i in range(32):
    sl=slice(8*i,8*i+8)
    eig.append(np.linalg.eigh(A[sl,sl]))
def objective(Z):
    return np.sum(Z*(A@Z))-2*np.sum(Z*F)
initial_obj=objective(Z)
last=initial_obj
for iteration in range(300):
    for i in range(32):
        sl=slice(8*i,8*i+8)
        force=F[sl]-A[sl]@Z+A[sl,sl]@Z[sl]
        ev,V=eig[i]
        ff=V.T@force
        ff2=np.sum(ff*ff,axis=1)
        def secular(mu):
            return np.sum(ff2/(ev+mu)**2)-radius2[i]
        lo=-ev[0]+max(1e-13,abs(ev[0])*1e-13)
        hi=max(1.,np.linalg.norm(force)/radius[i])
        while secular(hi)>0:
            hi=2*hi+1
        if secular(lo)<=0:
            raise RuntimeError("Unexpected hard case in the weight-norm constraint")
        mu=brentq(secular,lo,hi,xtol=1e-13)
        Z[sl]=V@(ff/(ev+mu)[:,None])
    now=objective(Z)
    if iteration in [0,1,4,9,19,49,99,199]:
        print("sweep",iteration+1,"quadratic objective",now,"change",last-now)
    if abs(now-last)<1e-12*max(1,abs(now)):
        break
    last=now
Xwhite=(cw+P@Z).reshape(32,9,3)
X=Xwhite@Chi
answer=X.transpose(0,2,1).reshape(32,3,3,3)
np.savez("/work/answer.npz",
         conv1_w=np.asarray(answer,dtype=np.float64),
         conv1_b=np.asarray(D["conv1_b"],dtype=np.float64))
# Auditable weight-only diagnostics.
delta=-B.copy()
delta[ix]+=X.reshape(288,3)
def metric_error(G):
    return np.einsum("pc,pq,cd,qd->",delta,G,C,delta)
def source_energy(G):
    return np.einsum("pc,pq,cd,qd->",B,G,C,B)
actual=np.einsum("ocp,cd,pq,odq->o",
                 answer.reshape(32,3,9),C,S9,answer.reshape(32,3,9))
gradient=A@Z-F
mus=np.array([-np.sum(gradient[8*i:8*i+8]*Z[8*i:8*i+8])/radius2[i] for i in range(32)])
tangent=gradient+np.repeat(mus,8)[:,None]*Z
print("Completed sweeps:",iteration+1)
print("Objective improvement:",initial_obj-objective(Z))
print("Relative direct coefficient error:",metric_error(Qd)/source_energy(Qd))
print("Relative composed coefficient error:",metric_error(Qf)/source_energy(Qf))
print("DC constraint maximum error:",np.max(np.abs(answer.sum(axis=(2,3))-dc)))
print("Relative norm constraint maximum error:",np.max(np.abs(actual/M["oldnorm"]-1)))
print("Tangent gradient norm:",np.linalg.norm(tangent))
print("Lagrangian Hessian minimum eigenvalue:",
      np.linalg.eigvalsh(A+np.diag(np.repeat(mus,8)))[0])
print("Weight range:",answer.min(),answer.max())
print("Bias exactly unchanged:",np.array_equal(D["conv1_b"],np.load("/work/answer.npz")["conv1_b"]))
print("No images or network outputs were used.")
with open("/work/design.json","w") as f:
    json.dump({"method":"sum-and-smooth-metric-norm constrained coefficient projection",
               "spectrum_exponent":3.25,"spectral_blur":.15,
               "spectral_low_cutoff":1/64,"colour_correlation":.95,
               "composed_metric_fraction":.25,"bias":"unchanged",
               "network_evaluations":0},f,indent=2)
