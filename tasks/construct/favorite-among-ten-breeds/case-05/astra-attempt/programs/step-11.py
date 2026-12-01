# WHY: Project and compress first-layer weight tensors in the inferred quadratic metric, preserving spatial moments; no input is processed.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
from weight_utils import *
D=np.load('/work/source_weights.npz')
G=np.load('/work/weight_geometry.npz')
R=np.load('/work/normalization_directions.npz')
P=np.load('/work/pixel_weight_metric.npz')
C=P['metric']+.002*np.eye(45)
idx=np.arange(45).reshape(3,3,5)[:,:,1:4].ravel()
Ct=C[np.ix_(idx,idx)]
cross=C[:,idx]
w=D['conv1_w'].reshape(32,45)
q0=np.linalg.solve(Ct,(w@cross).T).T
def moments(h,ww):
    y,x=np.meshgrid(np.arange(h)-h//2,np.arange(ww)-ww//2,indexing='ij')
    B=np.c_[np.ones(h*ww),y.ravel(),x.ravel()]
    return np.kron(np.eye(3),B)
Bs=moments(3,5); Bt=moments(3,3)
invB=np.linalg.solve(Ct,Bt)
q=q0+(w@Bs-q0@Bt)@np.linalg.inv(Bt.T@invB)@invB.T
srcE=w@psqrt(C)
newE=q@psqrt(Ct)
scale=np.linalg.norm(srcE,axis=1)/np.maximum(np.linalg.norm(newE,axis=1),1e-10)
q*=scale[:,None]
wnew=q.reshape(32,3,3,3)
bnew=R['beta1']-average_sum(wnew,64,stride=2)@R['m0']
pad=np.zeros((32,45)); pad[:,idx]=q
basisE=pad@psqrt(C)
source=normalized_rows(srcE,G['sigma1'],R['beta1'])
bases=normalized_rows(basisE,G['sigma1'],R['beta1'])
audit={}
s=open('/work/build_candidate.py').read()
exec(s[s.index('def positive_dictionary'):s.index('# Subset-specific')])
selected,merge=positive_dictionary(source,bases,16,G['importance_1'],'c1_metric')
old=embed_weights(D['conv1_w'],G['C0'],spatial_metric(3,5,.85))
target=G['sigma1']**2
print("Original metric relative norm discrepancy:",
      round(float(np.linalg.norm(np.sum(old*old,axis=1)-target)/np.linalg.norm(target)),4))
print("New metric relative norm discrepancy:",
      round(float(np.linalg.norm(np.sum(srcE*srcE,axis=1)-target)/np.linalg.norm(target)),4))
print("Projection scale quantiles",np.round(np.quantile(scale,[0,.25,.5,.75,1]),3))
projection_error=np.linalg.norm((w-pad)@psqrt(C))**2/np.linalg.norm(srcE)**2
print("First-layer resizing squared error:",round(float(projection_error),5))
C1=angular_metric(srcE,scalar_relu_sd(R['beta1'],G['sigma1']))
np.savez('/work/c1_metric_design.npz',w_all=wnew,b_all=bnew,index=selected,merge=merge,
         C1=C1,source_embedding=srcE,metric=C,metric_target=Ct,scale=scale)
