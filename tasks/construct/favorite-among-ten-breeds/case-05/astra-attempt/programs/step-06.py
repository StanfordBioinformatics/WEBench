# WHY: Finish the previously specified weight-only coefficient composition after the import-cache error.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
m=[None]+[R[f'm{i}'] for i in range(1,6)]
beta=[None]+[R[f'beta{i}'] for i in range(1,7)]
sigma1=scale_from_direction(m[1],beta[1])
sigma2=scale_from_direction(m[2],beta[2])
sigma3=np.maximum((m[3]-beta[3])/.85,.15)
C0=.85*np.ones((3,3))+.15*np.eye(3)
E1=embed_weights(D['conv1_w'],C0,spatial_metric(3,5,.85))
C1=angular_metric(E1,scalar_relu_sd(beta[1],sigma1))
E2=embed_weights(D['conv2_w'],C1,spatial_metric(5,3,.65))
C2=angular_metric(E2,scalar_relu_sd(beta[2],sigma2))
E3=embed_weights(D['conv3_w'],C2,spatial_metric(3,3,.55,dilation=2))
C3=angular_metric(E3,.82*sigma3)
W4=expand_group(D['conv4_w'])
W4[np.arange(96),np.arange(96),1,1]+=1.
E4=embed_weights(W4,C3,spatial_metric(3,3,.55))
sigma4geom=np.linalg.norm(E4,axis=1)
beta4=m[3]+beta[4]
sigma4id=scale_from_direction(m[4],beta4)
valid=m[4]>np.maximum(beta4,0)+.015
sigma4=np.where(valid,np.sqrt(np.maximum(sigma4geom,.15)*np.maximum(sigma4id,.15)),sigma4geom)
sigma4=np.clip(sigma4,.25,1.8)
sd4=scalar_relu_sd(beta4,sigma4)
gate4=np.clip(sd4/sigma4,.55,1.)
C4=angular_metric(E4,sd4)
sigma5=scale_from_direction(m[5],beta[5])
sd5=scalar_relu_sd(beta[5],sigma5)
gate5=sd5/sigma5
E5=embed_weights(D['conv5_w'],C4,spatial_metric(1,7,.55))
C5=angular_metric(E5,sd5)
E6=embed_weights(D['conv6_w'],C5,spatial_metric(7,1,.55))
sigma6=np.linalg.norm(E6,axis=1)
mu6=relu_gaussian_mean(beta[6],sigma6)
sd6=scalar_relu_sd(beta[6],sigma6)
gate6=sd6/np.maximum(sigma6,1e-10)
C6=angular_metric(E6,sd6)
tilt=.35*(C6@D['attn_q'])
tilt=np.clip(tilt,-.5*mu6,.75*mu6)
mg=mu6+tilt
grid=np.arange(8)-3.5
pool=np.exp(-(grid[:,None]**2+grid[None,:]**2)/(2*2.2**2))
pool/=pool.sum()
K=D['fc1_w'][:,:,None,None]*pool[None,None,:,:]*gate6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=gate5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=gate4[None,:,None,None]
K=adjoint_weights(K,W4)
head_center=D['fc1_w']@mg+D['fc1_b']
V=D['fc2_w'][D['subset'].astype(int)]
V-=V.mean(axis=0,keepdims=True)
importance={'head':np.sum(V*V,axis=0)}
last=importance['head']
last=(D['fc1_w']**2).T@last
importance['6']=last/last.mean()
for n in [6,5]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean()
    importance[str(n-1)]=last
last=np.sum(W4*W4,axis=(2,3)).T@last
last/=last.mean(); importance['3']=last
for n in [3,2]:
    last=np.sum(D[f'conv{n}_w']**2,axis=(2,3)).T@last
    last/=last.mean(); importance[str(n-1)]=last
cache=dict(C0=C0,C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
           sigma1=sigma1,sigma2=sigma2,sigma3=sigma3,
           sigma4=sigma4,sigma5=sigma5,sigma6=sigma6,
           K=K,head_center=head_center,mg=mg,gate4=gate4,gate5=gate5,gate6=gate6,pool=pool)
cache.update({'importance_'+k:v for k,v in importance.items()})
np.savez('/work/weight_geometry.npz',**cache)
for name,x in [('sigma1',sigma1),('sigma2',sigma2),('sigma3',sigma3),
               ('sigma4',sigma4),('sigma5',sigma5),('sigma6',sigma6),
               ('gate4',gate4),('gate5',gate5),('gate6',gate6),
               ('pooled center',mg),('head coefficient center',head_center)]:
    print(name,np.round(np.quantile(x,[0,.25,.5,.75,1]),3))
Q=np.einsum('oihw,ij->ohwj',K,psqrt(C3),optimize=True).reshape(-1,96)
s=np.linalg.svd(Q,compute_uv=False)
print("Late coefficient channel rank energies:",
      [(r,round(np.sum(s[:r]**2)/np.sum(s*s),4)) for r in [8,15,16,24,48]])
print("Saved composed coefficient bank:",K.shape)
