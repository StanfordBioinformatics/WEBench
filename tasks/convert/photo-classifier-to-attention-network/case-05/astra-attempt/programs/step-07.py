# WHY: Build additional weight operators and a weight-derived positive-semidefinite metric; no input examples are evaluated.
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape; mb,ib,hb,wb=B.shape
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
Ktail=compose(W['conv6_w'],compose(.5*W['conv5_w'],compose(.8*R4,.5*W['conv3_w'])))
J=np.zeros((128,96,13,13))
J[:,:32,:,:12]=KG['K']
J[:,32:,1:12,1:12]=Ktail
U=svd(J.reshape(128,-1),full_matrices=False)[0][:,:20]
V,s,_=svd(J.transpose(1,0,2,3).reshape(96,-1),full_matrices=False)
print('Joint input-channel rank energies',[(k,float(np.sum(s[:k]**2)/np.sum(s*s))) for k in [8,12,16,20,24]])
V=V[:,:16]
print('Conv2 branch Gram singular values',svd(V[32:],compute_uv=False))
# A stationary PSD metric, inferred through a least-squares relation between weight tensors.
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float).T
colors/=np.linalg.norm(colors,axis=0,keepdims=True)
lengths=np.array([0,.65,1.3,2.6,5.2,12.])
yy,xx=np.meshgrid(np.arange(3),np.arange(5),indexing='ij')
pos=np.column_stack([yy.ravel(),xx.ravel()])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
filters=W['conv1_w'].reshape(32,3,15)
columns=[]
for ci in range(3):
    f=np.einsum('cip,c->ip',filters,colors[:,ci]) if False else np.einsum('ocp,c->op',filters,colors[:,ci])
    for length in lengths:
        S=np.eye(15) if length==0 else np.exp(-dist/(2*length*length))
        columns.append(np.einsum('op,pq,oq->o',f,S,f))
A=np.column_stack(columns)
target=2*np.pi*G['m1']**2
# Small ridge selects a conservative solution among nearly equivalent weight metrics.
scale=np.linalg.norm(A,axis=0)
coef=nnls(np.vstack([A/scale, .015*np.eye(18)]),np.r_[target,np.zeros(18)])[0]/scale
print('Metric relative tensor residual',np.linalg.norm(A@coef-target)/np.linalg.norm(target))
print('Metric color/length coefficients',coef.reshape(3,6))
def metric(h,w):
    yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
    p=np.column_stack([yy.ravel(),xx.ravel()])
    d=np.sum((p[:,None]-p[None,:])**2,axis=2)
    C=np.zeros((3*h*w,3*h*w))
    for ci in range(3):
        for li,length in enumerate(lengths):
            S=np.eye(h*w) if length==0 else np.exp(-d/(2*length*length))
            C+=coef[ci*6+li]*np.kron(np.outer(colors[:,ci],colors[:,ci]),S)
    return C
Cpatch=metric(8,8)
print('Implied RGB metric diagonal',np.diag(Cpatch).reshape(3,64).mean(1))
# Linear conv1-conv2 polynomial, averaging the four conv2 positions per patch.
L2=np.zeros((64,192,3,3))
L2full=np.zeros((64,3,15,13))  # offsets y=-5..9, x=-4..8
for ky in range(5):
    for kx in range(3):
        for fy in range(3):
            for fx in range(5):
                prod=.125*(W['conv2_w'][:,:,ky,kx] @ W['conv1_w'][:,:,fy,fx])
                for ay in range(2):
                    for ax in range(2):
                        y=4*ay+2*(ky-2)+fy-1
                        x=4*ax+2*(kx-1)+fx-2
                        py,iy=divmod(y,8); px,ix=divmod(x,8)
                        for ch in range(3):
                            L2[:,ch*64+iy*8+ix,py+1,px+1]+=prod[:,ch]
                        L2full[:,:,y+5,x+4]+=prod
Cfull=metric(15,13)
flat=L2full.reshape(64,-1)
linstd=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',flat,Cfull,flat,optimize=True),0))
print('Linear conv2 norm-based scales',np.quantile(linstd,[0,.1,.5,.9,1]))
print('Source bias-derived conv2 scale proxy',np.quantile(G['m2']*np.sqrt(2*np.pi),[0,.1,.5,.9,1]))
np.savez('/work/joint_geometry.npz',J=J,U=U,V=V,Ktail=Ktail,L2=L2,L2full=L2full,
         Cpatch=Cpatch,metric_coef=coef,colors=colors,lengths=lengths,linstd=linstd)
