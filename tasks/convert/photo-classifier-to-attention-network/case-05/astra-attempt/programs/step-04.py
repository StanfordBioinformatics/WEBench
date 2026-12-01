# WHY: Compose linearized convolution weight operators on the target patch grid and inspect tensor ranks.
import numpy as np
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
def compose(A,B):
    # Matrix-valued polynomial product: A[out,mid,y,x], B[mid,in,y,x].
    oa,ma,ha,wa=A.shape
    mb,ib,hb,wb=B.shape
    assert ma==mb
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb] += np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
w2=W['conv2_w']
K2=np.zeros((64,32,3,2))
for ay in range(2):
    for ax in range(2):
        for iy in range(5):
            for ix in range(3):
                dy=(2*ay+iy-2)//4
                dx=(2*ax+ix-1)//4
                K2[:,:,dy+1,dx+1] += .25*w2[:,:,iy,ix]
K23=compose(.5*W['conv3_w'],.5*K2)
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
# Fixed sector gain for the rectifier after a positive residual stream.
K234=compose(.8*R4,K23)
K2345=compose(.5*W['conv5_w'],K234)
K=compose(W['conv6_w'],K2345)
print('composite kernel',K.shape,'Frobenius norm',np.linalg.norm(K))
for axis,name in [(0,'output channels'),(1,'input channels')]:
    a=np.moveaxis(K,axis,0).reshape(K.shape[axis],-1)
    s=np.linalg.svd(a,compute_uv=False)
    e=np.cumsum(s*s)/np.sum(s*s)
    print(name,[(r,round(float(e[min(r,len(s))-1]),4)) for r in [8,12,16,20,24,29,32,48,64]])
a=K.transpose(2,3,0,1).reshape(-1,128*32)
u,s,v=np.linalg.svd(a,full_matrices=False)
print('spatial energy',np.round(np.cumsum(s[:16]**2)/np.sum(s*s),4))
# Head sector gains depend only on the weight-row balance and norm.
fc=W['fc1_w']
gate=ndtr(.65*fc.sum(1)/np.maximum(np.linalg.norm(fc,axis=1),1e-12))
H=W['fc2_w'] @ (gate[:,None]*fc)
H-=H.mean(0,keepdims=True)
print('head sector range',np.quantile(gate,[0,.1,.5,.9,1]))
HK=np.einsum('co,oiyx->ciyx',H,K)
s=np.linalg.svd(HK.transpose(2,3,0,1).reshape(-1,8*32),compute_uv=False)
print('head-weighted spatial energy',np.round(np.cumsum(s[:16]**2)/np.sum(s*s),4))
np.savez('/work/kernel_geometry.npz',K=K,K2=K2,K23=K23,K234=K234,K2345=K2345,H=H,head_gate=gate)
