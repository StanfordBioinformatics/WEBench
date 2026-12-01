# WHY: Compute squared-weight connectivity paths backwards through the fixed architecture.
# These arrays are weight-derived sensitivity proxies, not activations or network evaluations.
import numpy as np
z=np.load("/work/source_weights.npz")
def back_paths(v,w,input_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    O,Ig,kh,kw=w.shape
    I=Ig*groups
    ih,iw=input_hw
    out=np.zeros((I,ih,iw))
    oh,ow=v.shape[1:]
    Og=O//groups
    for u in range(kh):
        ys=stride*np.arange(oh)+dilation*u-pad[0]
        oy=np.flatnonzero((ys>=0)&(ys<ih))
        for t in range(kw):
            xs=stride*np.arange(ow)+dilation*t-pad[1]
            ox=np.flatnonzero((xs>=0)&(xs<iw))
            yi,xi=np.meshgrid(ys[oy],xs[ox],indexing="ij")
            for g in range(groups):
                sub=v[g*Og:(g+1)*Og][:,oy[:,None],ox[None,:]].reshape(Og,-1)
                q=(w[g*Og:(g+1)*Og,:,u,t]**2).T@sub
                out[g*Ig:(g+1)*Ig,yi.ravel(),xi.ravel()]+=q
    return out
fc_path=(z["fc1_w"]**2).T@np.sum(z["fc2_w"]**2,axis=0)
v=np.broadcast_to(fc_path[:,None,None],(128,8,8)).copy()
v=back_paths(v,z["conv6_w"],(8,8),pad=(3,0))
v=back_paths(v,z["conv5_w"],(8,8),pad=(0,3))
v=v+back_paths(v,z["conv4_w"],(8,8),pad=(1,1),groups=4)
v=np.repeat(np.repeat(v,2,axis=1),2,axis=2)/4
v=back_paths(v,z["conv3_w"],(16,16),pad=(2,2),dilation=2)
v=back_paths(v,z["conv2_w"],(32,32),stride=2,pad=(2,1))
v/=v.mean(axis=(1,2),keepdims=True)
profile=v.mean(axis=0)
print("Relative column connectivity:",np.round(profile.mean(axis=0),4))
print("Relative row connectivity:",np.round(profile.mean(axis=1),4))
print("Boundary masses [top, left, right]:",profile[0].sum()/profile.sum(),
      profile[:,0].sum()/profile.sum(),profile[:,-1].sum()/profile.sum())
print("Uniform boundary mass:",1/32)
print("Per-channel relative left/right column connectivity:")
print(np.round(np.stack([v[:,:,0].mean(axis=1),v[:,:,-1].mean(axis=1)],axis=1),3))
np.savez("/work/downstream_weight_paths.npz",paths=v,profile=profile)
