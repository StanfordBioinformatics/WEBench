# WHY: Rebuild using the improved first-layer weight metric while retaining fixed, regularized assumptions for later layers.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G0=np.load('/work/weight_geometry.npz')
P=np.load('/work/c1_metric_design.npz')
C1=P['C1']
E2=embed_weights(D['conv2_w'],C1,spatial_metric(5,3,.65))
C2=angular_metric(E2,scalar_relu_sd(R['beta2'],G0['sigma2']))
E3=embed_weights(D['conv3_w'],C2,spatial_metric(3,3,.55,dilation=2))
C3=angular_metric(E3,.82*G0['sigma3'])
W4=expand_group(D['conv4_w']); W4[np.arange(96),np.arange(96),1,1]+=1.
E4=embed_weights(W4,C3,spatial_metric(3,3,.55))
sigma4geom=np.linalg.norm(E4,axis=1)
beta4=R['m3']+R['beta4']
sigma4id=scale_from_direction(R['m4'],beta4)
valid=R['m4']>np.maximum(beta4,0)+.015
sigma4=np.where(valid,np.sqrt(np.maximum(sigma4geom,.15)*np.maximum(sigma4id,.15)),sigma4geom)
sigma4=np.clip(sigma4,.25,1.8)
sd4=scalar_relu_sd(beta4,sigma4)
gate4=np.clip(sd4/sigma4,.55,1.)
C4=angular_metric(E4,sd4)
sigma5=G0['sigma5']; sd5=scalar_relu_sd(R['beta5'],sigma5)
gate5=sd5/sigma5
E5=embed_weights(D['conv5_w'],C4,spatial_metric(1,7,.55))
C5=angular_metric(E5,sd5)
E6=embed_weights(D['conv6_w'],C5,spatial_metric(7,1,.55))
sigma6=np.linalg.norm(E6,axis=1)
mu6=relu_gaussian_mean(R['beta6'],sigma6)
sd6=scalar_relu_sd(R['beta6'],sigma6)
gate6=sd6/np.maximum(sigma6,1e-10)
C6=angular_metric(E6,sd6)
mg=mu6+np.clip(.35*(C6@D['attn_q']),-.5*mu6,.75*mu6)
K=D['fc1_w'][:,:,None,None]*G0['pool'][None,None,:,:]*gate6[None,:,None,None]
K=adjoint_weights(K,D['conv6_w'])
K*=gate5[None,:,None,None]
K=adjoint_weights(K,D['conv5_w'])
K*=gate4[None,:,None,None]
K=adjoint_weights(K,W4)
cache={k:np.asarray(G0[k]) for k in G0.files}
cache.update(C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,
             sigma4=sigma4,sigma6=sigma6,gate4=gate4,gate5=gate5,gate6=gate6,
             K=K,mg=mg,head_center=D['fc1_w']@mg+D['fc1_b'])
np.savez('/work/weight_geometry_pixel.npz',**cache)
shutil.copy('/work/answer.npz','/work/candidate_fixed_metric.npz')
s=open('/work/build_candidate.py').read()
s=s.replace("G=np.load('/work/weight_geometry.npz')","G=np.load('/work/weight_geometry_pixel.npz')")
start=s.index('# First convolution:')
end=s.index('# Second convolution:')
new=r'''
# First convolution: improved PSD metric, DC and first-moment preservation.
PD=np.load('/work/c1_metric_design.npz')
w1all=PD['w_all'].copy()
b1all=PD['b_all'].copy()
a1=PD['scale'].copy()
e1src=PD['source_embedding']
padded=np.zeros_like(D['conv1_w']); padded[:,:,:,1:4]=w1all
e1bases=padded.reshape(32,-1)@psqrt(PD['metric'])
e1src=normalized_rows(e1src,G['sigma1'],R['beta1'])
e1bases=normalized_rows(e1bases,G['sigma1'],R['beta1'])
i1,M1=positive_dictionary(e1src,e1bases,16,v1,'c1')
mu1=R['m1'][i1]
C1new=G['C1'][np.ix_(i1,i1)]

'''
s=s[:start]+new+s[end:]
open('/work/build_pixel_candidate.py','w').write(s)
exec(compile(s,'/work/build_pixel_candidate.py','exec'))
shutil.copy('/work/answer.npz','/work/candidate_pixel.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_pixel.npz')
