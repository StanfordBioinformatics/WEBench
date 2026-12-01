# WHY: Derive a PSD downstream-sensitivity metric from fc2 weights and
# weight-tensor moments, without evaluating any particular input.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from numpy.polynomial.legendre import leggauss
from pooled_compress import PooledTensorFactor
D=np.load("/work/folded.npz"); M=np.load("/work/weight_metric.npz"); G=np.load("/work/pooled_geometry.npz")
A=D["A"]; B=D["B"]; gam=M["gamma"]; beta=M["beta"]; delta=G["delta"]
within=np.maximum(.25,1-np.mean(delta**2,axis=0))
Rtu=G["Rtu"]*np.sqrt(within)[None,None,:,None]*np.sqrt(within)[None,None,None,:]
obj=PooledTensorFactor(Rtu,delta,A*gam[None,:],beta/gam,d=48,P=8,pweights=G["pweights"])
# Recover the absolute horizontal pooling scale from weight autocorrelations.
w5=np.asarray(W["conv5_w"],float).reshape(128,96,7)
norm=np.sum(w5*w5,axis=(1,2))
t5=W["bn5_beta"]/W["bn5_gamma"]
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
aut=[]
for lag in range(8):
    corr=np.sum(w5[:,:,:7-lag]*w5[:,:,lag:],axis=(1,2))/norm if lag<7 else np.zeros(128)
    cv=np.zeros(128)
    for p in range(1,33):
        al=ndtr(t5) if p==1 else phi*eval_hermitenorm(p-2,-t5)/np.sqrt(factorial(p))
        cv+=(W["bn5_gamma"]*al)**2*corr**p
    aut.append(1. if lag==0 else np.mean(cv/M["var5"]))
aut=np.clip(np.array(aut),0,1)
horizontal=(8+2*np.sum((8-np.arange(1,8))*aut[1:]))/64
cov=np.zeros((128,128)); parts=[]; rp=np.ones_like(Rtu)
for pi in range(8):
    rp*=Rtu
    Cp=np.zeros((128,128))
    for s in range(8):
        for t in range(8):
            Cp+=obj.Sp[pi,s]@rp[s,t]@obj.Sp[pi,t].T/64
    parts.append(Cp)
    cov+=horizontal*G["pweights"][pi]*Cp
cov=(cov+cov.T)/2
mean=D["a"]+A@(gam*obj.mus)
sd=np.sqrt(np.maximum(np.diag(cov),1e-12))
z=mean/sd
prob=ndtr(z)
rho=cov/np.outer(sd,sd)
rho=np.clip(rho,-.999999, .999999)
# Deterministic quadrature of the scalar bivariate-normal CDF identity.
# It is applied to a weight-derived Gram matrix, not to sampled activations.
nodes,weights=leggauss(96)
joint=np.outer(prob,prob)
zi=z[:,None]; zj=z[None,:]
for x,w in zip(nodes,weights):
    rr=rho*(x+1)/2
    integrand=np.exp(-(zi*zi-2*rr*zi*zj+zj*zj)/(2*(1-rr*rr)))/(2*np.pi*np.sqrt(1-rr*rr))
    joint+=w*rho/2*integrand
np.fill_diagonal(joint,prob)
Bc=B-B.mean(0)
metric=(Bc.T@Bc)*joint
metric=(metric+metric.T)/2
# A fixed isotropic safeguard limits reliance on the moment approximation.
metric=.9*metric+.1*np.trace(metric)/128*np.eye(128)
metric/=np.trace(metric)/128
ev,E=np.linalg.eigh(metric)
ev=np.maximum(ev,1e-6)
Q=(E*np.sqrt(ev)[None,:])@E.T
print("Horizontal pooling scale",horizontal)
print("FC1 mean quantiles",np.quantile(mean,[0,.1,.25,.5,.75,.9,1]))
print("FC1 scalar std quantiles",np.quantile(sd,[0,.1,.25,.5,.75,.9,1]))
print("Analytic gate probabilities",np.quantile(prob,[0,.1,.25,.5,.75,.9,1]))
print("Sensitivity metric eigenvalues",np.r_[ev[:5],ev[-12:]])
print("Moment covariance minimum eigenvalue",np.linalg.eigvalsh(cov)[0])
np.savez("/work/downstream_metric.npz",Q=Q,metric=metric,cov=cov,mean=mean,prob=prob,
         horizontal=horizontal,cov_parts=np.stack(parts),joint=joint)
