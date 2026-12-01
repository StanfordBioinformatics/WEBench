# WHY: Calibrate positive spatial weight metrics against weight-derived normalization scales and compose a second coefficient bank, without evaluating a network.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G0=np.load('/work/weight_geometry.npz')
P=np.load('/work/c1_metric_design.npz')
nodes=np.array([0.,.3,.6,.8,.95,.995])
prior=np.array([.05,.1,.35,.3,.15,.05])
def space_mix(h,w,theta,dilation=1):
    return sum(t*spatial_metric(h,w,float(r),dilation) for t,r in zip(theta,nodes))
def qmetric(E,beta,sigma):
    U=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
    rho=np.clip(U@U.T,-1,1)
    t=beta/np.maximum(sigma,1e-12)
    a=sigma*ndtr(t)
    b=sigma*np.exp(-.5*t*t)/np.sqrt(4*np.pi)
    sd=scalar_relu_sd(beta,sigma)
    diagonal=np.maximum(sd*sd-a*a-b*b,1e-10)
    return a[:,None]*rho*a[None,:]+b[:,None]*(rho*rho)*b[None,:]+np.diag(diagonal)
def fit_space(w,C,sigma,dilation=1,valid=None,label=''):
    h,k=w.shape[2:]
    A=np.stack([np.sum(embed_weights(w,C,spatial_metric(h,k,float(r),dilation))**2,axis=1)
                for r in nodes],axis=1)
    target=sigma*sigma
    if valid is None: valid=np.ones(len(w),dtype=bool)
    scale=np.maximum(target[valid],.05)
    X=A[valid]/scale[:,None]; y=target[valid]/scale
    def fun(t):
        e=X@t-y
        return np.mean(e*e)+.02*np.sum((t-prior)**2)
    def jac(t):
        return 2*(X.T@(X@t-y))/len(y)+.04*(t-prior)
    opt=minimize(fun,prior,jac=jac,method='SLSQP',bounds=[(0,1)]*len(nodes),
                 constraints={'type':'eq','fun':lambda t: t.sum()-1,'jac':lambda t:np.ones_like(t)},
                 options={'ftol':1e-12,'maxiter':1000})
    t=opt.x
    err=np.linalg.norm(A[valid]@t-target[valid])/np.linalg.norm(target[valid])
    print(label,"spatial mixture",np.round(t,3),"lag-one metric",round(float(t@nodes),3),
          "relative norm residual",round(float(err),3))
    return t

s1=G0['sigma1']; s2=G0['sigma2']; s3=G0['sigma3']
beta1=R['beta1']; beta2=R['beta2']
E1=P['source_embedding']
C1=qmetric(E1,beta1,s1)
t2=fit_space(D['conv2_w'],C1,s2,label='conv2')
E2=embed_weights(D['conv2_w'],C1,space_mix(5,3,t2))
C2=qmetric(E2,beta2,s2)
t3=fit_space(D['conv3_w'],C2,s3,dilation=2,label='conv3')
E3=embed_weights(D['conv3_w'],C2,space_mix(3,3,t3,2))
pool_beta=mean_parameter(R['m3'],s3)
C3=qmetric(E3,pool_beta,s3)
W4=expand_group(D['conv4_w']); W4[np.arange(96),np.arange(96),1,1]+=1
beta4=R['m3']+R['beta4']
s4id=scale_from_direction(R['m4'],beta4)
valid=R['m4']>np.maximum(beta4,0)+.025
s4target=np.where(valid,np.clip(s4id,.25,1.8),G0['sigma4'])
t4=fit_space(W4,C3,s4target,valid=valid,label='residual4')
E4=embed_weights(W4,C3,space_mix(3,3,t4))
s4geom=np.linalg.norm(E4,axis=1)
s4=np.where(valid,.7*s4target+.3*s4geom,s4geom)
s4=np.clip(s4,.25,1.8)
C4=qmetric(E4,beta4,s4)
g4=scalar_relu_sd(beta4,s4)/s4
s5=G0['sigma5']
t5=fit_space(D['conv5_w'],C4,s5,label='conv5')
E5=embed_weights(D['conv5_w'],C4,space_mix(1,7,t5))
C5=qmetric(E5,R['beta5'],s5)
E6=embed_weights(D['conv6_w'],C5,space_mix(7,1,t5))
s6=np.linalg.norm(E6,axis=1)
C6=qmetric(E6,R['beta6'],s6)
g5=scalar_relu_sd(R['beta5'],s5)/s5
g6=scalar_relu_sd(R['beta6'],s6)/np.maximum(s6,1e-10)
mu6=relu_gaussian_mean(R['beta6'],s6)
tilt=np.clip(.35*(C6@D['attn_q']),-.5*mu6,.75*mu6)
mg=mu6+tilt
pool=G0['pool']
K=D['fc1_w'][:,:,None,None]*pool[None,None,:,:]*g6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=g5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=g4[None,:,None,None]
K=adjoint_weights(K,W4)
cache={k:np.asarray(G0[k]) for k in G0.files}
cache.update(C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
             sigma4=s4,sigma6=s6,gate4=g4,gate5=g5,gate6=g6,mg=mg,
             K=K,head_center=D['fc1_w']@mg+D['fc1_b'],
             spatial_nodes=nodes,theta2=t2,theta3=t3,theta4=t4,theta5=t5,
             head_spatial=space_mix(8,8,t4),pool_beta=pool_beta)
np.savez('/work/weight_geometry_v2.npz',**cache)
for label,a in [('sigma4',s4),('sigma6',s6),('pooled direction',mg),('gate4',g4)]:
    print(label,np.round(np.quantile(a,[0,.25,.5,.75,1]),3))
print("Valid residual-scale identities:",int(valid.sum()),"of 96")
# Persist these pure weight-metric functions for construction.
code=open('/work/weight_utils.py').read()
addition=r'''
def quadratic_metric(E,beta,sigma):
    U=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
    rho=np.clip(U@U.T,-1,1)
    t=beta/np.maximum(sigma,1e-12)
    a=sigma*ndtr(t)
    b=sigma*np.exp(-.5*t*t)/np.sqrt(4*np.pi)
    sd=scalar_relu_sd(beta,sigma)
    return a[:,None]*rho*a[None,:]+b[:,None]*(rho*rho)*b[None,:]+np.diag(np.maximum(sd*sd-a*a-b*b,1e-10))

def mixed_spatial(h,w,theta,nodes,dilation=1):
    return sum(t*spatial_metric(h,w,float(r),dilation) for t,r in zip(theta,nodes))
'''
open('/work/weight_utils.py','w').write(code+addition)
