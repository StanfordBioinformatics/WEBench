# WHY: Compose convolution coefficients with head weights to inspect weight-only spatial templates.
import numpy as np
w=np.load("/work/weights_copy.npz")
def adj(K,V,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    # Algebraic contraction of coefficient tensors, not source-network evaluation.
    nc,h,ww=shape
    out=np.zeros((V.shape[0],nc,h,ww))
    oc,ic,kh,kw=K.shape
    og=oc//groups
    for gr in range(groups):
        for a in range(kh):
            iy=np.arange(V.shape[2])*stride-pad[0]+a*dilation
            vy=np.where((iy>=0)&(iy<h))[0]
            for b in range(kw):
                ix=np.arange(V.shape[3])*stride-pad[1]+b*dilation
                vx=np.where((ix>=0)&(ix<ww))[0]
                v=V[:,gr*og:(gr+1)*og][:,:,vy][:,:,:,vx]
                t=np.einsum("oi,nohw->nihw",K[gr*og:(gr+1)*og,:,a,b],v,optimize=True)
                for ii,y in enumerate(iy[vy]):
                    out[:,gr*ic:(gr+1)*ic,y,ix[vx]]+=t[:,:,ii,:].transpose(2,0,1)
    return out
B=(w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"]
V=np.zeros((8,128,8,8));V[:,:,3:5,3:5]=B[:,:,None,None]/4
V=adj(w["conv6_w"],V,(128,8,8),pad=(3,0))
V=adj(w["conv5_w"],V,(96,8,8),pad=(0,3))
V=V+.5*adj(w["conv4_w"],V,(96,8,8),pad=(1,1),groups=4)
V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)/4 # fixed averaging coefficient
V=adj(w["conv3_w"],V,(64,16,16),pad=(2,2),dilation=2)
V=adj(w["conv2_w"],V,(32,32,32),stride=2,pad=(2,1))
V=adj(w["conv1_w"],V,(3,64,64),stride=2,pad=(1,2))
np.save("/work/spatial_weight_templates.npy",V)
for i,j in [(3,5),(1,4),(4,5)]:
    T=V[i]-V[j]
    gray=T.sum(0).reshape(8,8,8,8).mean((1,3))
    gray/=np.max(np.abs(gray))
    rb=(T[0]-T[2]).reshape(8,8,8,8).mean((1,3))
    rb/=np.max(np.abs(rb))
    print("contrast",i,j,"coarse gray\n",np.round(gray,2))
    print("red-blue\n",np.round(rb,2))
