# WHY: Solve independent equations among folded weights and biases to define weight-space coordinates.
import numpy as np, sys
from scipy.optimize import lsq_linear
sys.path.insert(0,"/work")
from weight_design import *
S=np.load("/work/source_weights.npz")
E=np.load("/work/early_stage.npz")
def spatial_mean_matrix(w,size,offset_y,offset_x):
    fy=1-np.abs(np.asarray(offset_y))/size
    fx=1-np.abs(np.asarray(offset_x))/size
    return np.einsum("oiyx,y,x->oi",w,fy,fx)
W4=np.zeros((96,96,3,3))
for g in range(4):
    W4[g*24:(g+1)*24,g*24:(g+1)*24]=S["conv4_w"][g*24:(g+1)*24]
equations=[
    (1,spatial_mean_matrix(S["conv2_w"],32,[-2,-1,0,1,2],[-1,0,1]),S["conv2_b"],.4),
    (2,spatial_mean_matrix(S["conv3_w"],16,[-2,0,2],[-2,0,2]),S["conv3_b"],.4),
    (3,spatial_mean_matrix(W4,8,[-1,0,1],[-1,0,1]),S["conv4_b"],1.0),
    (4,spatial_mean_matrix(S["conv5_w"],8,[0],[-3,-2,-1,0,1,2,3]),S["conv5_b"],1.1),
    (5,spatial_mean_matrix(S["conv6_w"],8,[-3,-2,-1,0,1,2,3],[0]),S["conv6_b"],.4),
]
anchors={}
for i,A,b,prior in equations:
    lam=.5*np.median(np.sum(A*A,axis=0))
    AA=np.r_[A,np.sqrt(lam)*np.eye(A.shape[1])]
    bb=np.r_[-b,np.full(A.shape[1],np.sqrt(lam)*prior)]
    sol=lsq_linear(AA,bb,bounds=(.02,3.0),tol=1e-11).x
    anchors[f"anchor{i}"]=sol
    anchors[f"equation{i}"]=A
    print(i,"coordinate range",np.round(np.quantile(sol,[0,.25,.5,.75,1]),3),
          "bias-equation relative residual",round(float(np.linalg.norm(A@sol+b)/np.linalg.norm(b)),3))
np.savez("/work/bias_coordinates.npz",**anchors)

extra = r'''
def metric_centered(w,b,anchor,ell=1.2,scale=.6,bias_scale=1.0):
    o,n,h,k=w.shape
    pos=np.array([(i,j) for i in range(h) for j in range(k)])
    L=np.linalg.cholesky(spatial_cov(pos,ell))
    z=(w.reshape(o,n,h*k)@L).reshape(o,-1)
    bc=b+w.sum((2,3))@anchor
    return np.c_[scale*z,bias_scale*bc]
'''
with open("/work/weight_design.py","a") as f:f.write(extra)
print("Saved independent weight-derived coordinates.")
