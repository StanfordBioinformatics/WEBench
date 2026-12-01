# WHY: Fit a positive-semidefinite weight-norm metric to normalization identities derived from source weights and biases, not to examples or activations.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import lsq_linear
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry.npz')
W1=D['conv1_w'].reshape(32,-1)
y,x=np.meshgrid(np.arange(3)-1,np.arange(5)-2,indexing='ij')
pos=np.c_[y.ravel(),x.ravel()]
d2=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
lengths=np.array([.3,.6,1.,2.,4.,8.,100.])
bases=[]
for c in colors:
    for ell in lengths:
        bases.append(np.kron(np.outer(c,c),np.exp(-d2/(2*ell*ell))))
bases=np.asarray(bases)
A=np.einsum('oi,kij,oj->ok',W1,bases,W1,optimize=True)
target=G['sigma1']**2
prior_spatial=np.array([.02,.03,.10,.20,.20,.20,.25])
prior=np.r_[2.7*prior_spatial,.15*prior_spatial,.15*prior_spatial]
colscale=np.linalg.norm(A,axis=0)
As=A/colscale
reg=.025
theta_scaled=lsq_linear(np.vstack([As,np.sqrt(reg)*np.eye(len(bases))]),
                       np.r_[target,np.sqrt(reg)*prior*colscale],
                       bounds=(0,np.inf),tol=1e-12).x
theta=theta_scaled/colscale
metric=np.einsum('k,kij->ij',theta,bases)
pred=A@theta
print("Relative quadratic norm residual:",round(float(np.linalg.norm(pred-target)/np.linalg.norm(target)),4))
print("Color-mode variances:",np.round(theta.reshape(3,-1).sum(1),4))
print("Length-scale coefficients:\n",np.round(theta.reshape(3,-1),4))
print("Actual/target norm ratios:",np.round(np.sqrt(pred/target),3))
print("Pixel covariance at one position:\n",np.round(metric[np.ix_([0,15,30],[0,15,30])],3))
print("R,G,B horizontal neighbor correlations:",
      [round(float(metric[i*15+7,i*15+8]/metric[i*15+7,i*15+7]),4) for i in range(3)])
np.savez('/work/pixel_weight_metric.npz',theta=theta,colors=colors,lengths=lengths,
         metric=metric,relative_residual=np.array(np.linalg.norm(pred-target)/np.linalg.norm(target)))
