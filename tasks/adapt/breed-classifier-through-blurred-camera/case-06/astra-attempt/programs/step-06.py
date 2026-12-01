# WHY: Compute position sensitivity proxies from absolute-weight path products.
# This is weight/architecture algebra, not a forward pass or an activation calculation.
import numpy as np
z=np.load("/work/source_weights.npz")
def back_paths(mass, weight, in_hw, stride=1, dilation=1, groups=1):
    co,ci,kh,kw=weight.shape
    ih,iw=in_hw
    oh,ow=mass.shape[1:]
    ph=dilation*(kh-1)//2
    pw=dilation*(kw-1)//2
    result=np.zeros((ci*groups,ih,iw))
    per=co//groups
    for g in range(groups):
        for a in range(kh):
            hi=np.arange(oh)*stride-ph+a*dilation
            okh=(hi>=0)&(hi<ih)
            for b in range(kw):
                wi=np.arange(ow)*stride-pw+b*dilation
                okw=(wi>=0)&(wi<iw)
                M=mass[g*per:(g+1)*per][:,okh][:,:,okw].reshape(per,-1)
                V=abs(weight[g*per:(g+1)*per,:,a,b]).T@M
                rr,cc=np.meshgrid(hi[okh],wi[okw],indexing="ij")
                result[g*ci:(g+1)*ci,rr,cc]+=V.reshape(ci,*rr.shape)
    return result
channel=abs(z["fc1_w"]).T@abs(z["fc2_w"]).sum(0)
mass=np.broadcast_to(channel[:,None,None],(128,8,8)).copy()
mass=back_paths(mass,z["conv6_w"],(8,8))
mass=back_paths(mass,z["conv5_w"],(8,8))
mass=mass+back_paths(mass,z["conv4_w"],(8,8),groups=4)
mass=np.repeat(np.repeat(mass,2,axis=1),2,axis=2)
mass=back_paths(mass,z["conv3_w"],(16,16),dilation=2)
mass=back_paths(mass,z["conv2_w"],(32,32),stride=2)
pos=mass.sum(0); pos/=pos.mean()
print("Position weights (every fourth position):\n",np.round(pos[::4,::4],2))
print("Top, bottom, left, right means:",[pos[0].mean(),pos[-1].mean(),pos[:,0].mean(),pos[:,-1].mean()])
print("Central 16x16 mean:",pos[8:24,8:24].mean())
np.save("/work/position_weight.npy",pos)
