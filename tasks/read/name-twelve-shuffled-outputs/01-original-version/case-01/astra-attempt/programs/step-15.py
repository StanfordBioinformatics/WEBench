# WHY: Measure spatial extent and asymmetry of class-associated deep composite weight kernels.
import numpy as np, sys
sys.path.insert(0,"/work")
from kernel_tools import contract
def stats(t):
    q=np.maximum(t,0).sum(axis=1)
    q/=q.sum(axis=(1,2),keepdims=True)
    yy,xx=np.indices(q.shape[1:]); yy=yy-(q.shape[1]-1)/2;xx=xx-(q.shape[2]-1)/2
    my=(q*yy).sum(axis=(1,2));mx=(q*xx).sum(axis=(1,2))
    vy=(q*yy**2).sum(axis=(1,2))-my**2
    vx=(q*xx**2).sum(axis=(1,2))-mx**2
    return np.stack([my,mx,np.sqrt(vy),np.sqrt(vx),np.sqrt(vx/vy)],axis=1)
P=np.maximum
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
T=P(P(F,0)@W["fc1_w"],0)
s=np.zeros((8,8));s[3:5,3:5]=.25
T=T[:,:,None,None]*s
levels={}
T=P(contract(T,W["conv6_w"],(128,8,8),pad=(3,0)),0)
T=P(contract(T,W["conv5_w"],(96,8,8),pad=(0,3)),0)
levels["after conv5 contraction"]=stats(T)
T=P(T+contract(T,W["conv4_w"],(96,8,8),pad=(1,1),groups=4),0)
levels["after residual contraction"]=stats(T)
T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
T=P(contract(T,W["conv3_w"],(64,16,16),pad=(2,2),dil=2),0)
levels["after conv3 contraction"]=stats(T)
print("Columns: mean y, mean x, sd y, sd x, width/height")
for key,a in levels.items():
    print(key)
    for i in range(12):print(i,a[i].round(3))
np.savez("/work/spatial_descriptors.npz",**{f"level{i}":a for i,a in enumerate(levels.values())})
