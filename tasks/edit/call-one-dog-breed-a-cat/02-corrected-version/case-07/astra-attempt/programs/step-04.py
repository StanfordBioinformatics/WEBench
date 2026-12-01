# WHY: Form weight-only linear adjoint templates; no image is passed through the network.
import numpy as np
from scipy.ndimage import zoom
def adj(v, w, shape, stride=1, pad=(0,0), dilation=1, groups=1):
    # v indexes directions, output channels, height, width.
    n, co, ho, wo = v.shape
    ci, hi, wi = shape
    out=np.zeros((n,ci,hi,wi),dtype=np.float64)
    og=co//groups; ig=ci//groups
    for ky in range(w.shape[2]):
        yy=np.arange(ho)*stride-pad[0]+ky*dilation
        vy=np.flatnonzero((yy>=0)&(yy<hi))
        for kx in range(w.shape[3]):
            xx=np.arange(wo)*stride-pad[1]+kx*dilation
            vx=np.flatnonzero((xx>=0)&(xx<wi))
            if len(vy)==0 or len(vx)==0: continue
            for gr in range(groups):
                t=np.einsum("oi,nohw->nihw",
                    w[gr*og:(gr+1)*og,:,ky,kx],
                    v[:,gr*og:(gr+1)*og][:,:,vy][:,:,:,vx], optimize=True)
                for iy,y in enumerate(yy[vy]):
                    out[:,gr*ig:(gr+1)*ig,y,xx[vx]] += t[:,:,iy,:].transpose(2,0,1) if False else t[:,:,iy,:]
    return out

ids=np.array([90,54,79,91,88,32,80,103,67,106,37])
v=np.zeros((len(ids),128,8,8))
v[:,:,:,:]=W["fc1_w"][ids,:,None,None]/64.
v=adj(v,W["conv6_w"],(128,8,8),pad=(3,0))
v=adj(v,W["conv5_w"],(96,8,8),pad=(0,3))
v=v+adj(v,W["conv4_w"],(96,8,8),pad=(1,1),groups=4)
v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4.
v=adj(v,W["conv3_w"],(64,16,16),pad=(2,2),dilation=2)
v=adj(v,W["conv2_w"],(32,32,32),stride=2,pad=(2,1))
v=adj(v,W["conv1_w"],(3,64,64),stride=2,pad=(1,2))
np.savez("/work/weight_templates.npz",ids=ids,templates=v)
chars=np.array(list(" .:-=+*#%@"))
for i,t in zip(ids,v):
    z=t.mean(0).reshape(16,4,16,4).mean((1,3))
    z=z/(np.max(np.abs(z))+1e-12)
    print("unit",i,"template RGB sums:",np.round(t.sum((1,2)),3))
    print("RGB norms:",np.round(np.linalg.norm(t.reshape(3,-1),axis=1),3))
    print("\n".join("".join(chars[row]) for row in np.clip(((z+1)*4.5).astype(int),0,9)))
