# WHY: Compute downstream squared-weight path sums, not network activations,
# to obtain a geometry-aware weighting of first-layer kernel errors.
import numpy as np
D=np.load("/work/source_weights.npz")

def reverse_squared_paths(out_paths,w,in_shape,stride=1,pad=(0,0),dilation=1,groups=1):
    co,ho,wo=out_paths.shape
    ci,hi,wi=in_shape
    kh,kw=w.shape[2:]
    ans=np.zeros(in_shape,dtype=np.float64)
    cig=ci//groups; cog=co//groups
    for u in range(kh):
        iy=np.arange(ho)*stride+dilation*u-pad[0]
        oy=np.flatnonzero((iy>=0)&(iy<hi))
        for v in range(kw):
            ix=np.arange(wo)*stride+dilation*v-pad[1]
            ox=np.flatnonzero((ix>=0)&(ix<wi))
            for g in range(groups):
                os=slice(g*cog,(g+1)*cog)
                ins=slice(g*cig,(g+1)*cig)
                coeff=w[os,:,u,v]**2
                values=out_paths[os][:,oy[:,None],ox[None,:]]
                contribution=np.einsum("oc,oyx->cyx",coeff,values,optimize=True)
                ans[ins,iy[oy,None],ix[None,ox]]+=contribution
    return ans

dense=(D["fc1_w"]**2).T@np.sum(D["fc2_w"]**2,axis=0)
p6=np.broadcast_to(dense[:,None,None],(128,8,8)).copy()
p5=reverse_squared_paths(p6,D["conv6_w"],(128,8,8),pad=(3,0))
p4=reverse_squared_paths(p5,D["conv5_w"],(96,8,8),pad=(0,3))
p3=p4+reverse_squared_paths(p4,D["conv4_w"],(96,8,8),pad=(1,1),groups=4)
prepool=np.repeat(np.repeat(p3,2,axis=1),2,axis=2)/4
p2=reverse_squared_paths(prepool,D["conv3_w"],(64,16,16),pad=(2,2),dilation=2)
p1=reverse_squared_paths(p2,D["conv2_w"],(32,32,32),stride=2,pad=(2,1))
p1/=p1.mean(axis=(1,2),keepdims=True)
mean=p1.mean(axis=0)
print("Mean column path importance:",np.round(mean.mean(axis=0),3))
print("Mean row path importance:",np.round(mean.mean(axis=1),3))
print("Border / full mean:",
      "left",mean[:,0].mean(),"right",mean[:,-1].mean(),"top",mean[0].mean())
print("Mean 8x8 blocks of first-layer position importance:")
print(np.round(mean.reshape(8,4,8,4).mean(axis=(1,3)),3))

G=np.load("/work/padding_geometry.npz")
pos=G["pos"]
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+pos[None,:,:]>=0)&
             (centres[:,None,:]+pos[None,:,:]<64),axis=2).astype(float)
masks=np.einsum("op,pi,pj->oij",p1.reshape(32,-1)/1024,valid,valid)
np.savez("/work/path_geometry.npz",importance=p1,masks=masks,mean_mask=masks.mean(axis=0))
print("Average position-weighted mask:\n",np.round(masks.mean(axis=0),4))
