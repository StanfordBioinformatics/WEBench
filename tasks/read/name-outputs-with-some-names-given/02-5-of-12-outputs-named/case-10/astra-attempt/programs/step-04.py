# WHY: Construct input-independent transpose-weight templates for each class direction.
# These are algebraic weight visualizations, not evaluations of the source network.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load("/work/weights.npz")
def transpose_weight(v,K,out_hw,stride=1,pad=(0,0),dil=1,groups=1):
    B,O,H,Q=v.shape; I=K.shape[1]*groups
    ans=np.zeros((B,I,*out_hw),dtype=np.float64)
    for dy in range(K.shape[2]):
        yy=np.arange(H)*stride-pad[0]+dy*dil
        ys=np.where((yy>=0)&(yy<out_hw[0]))[0]
        for dx in range(K.shape[3]):
            xx=np.arange(Q)*stride-pad[1]+dx*dil
            xs=np.where((xx>=0)&(xx<out_hw[1]))[0]
            if not len(ys) or not len(xs):continue
            for g in range(groups):
                oo=slice(g*O//groups,(g+1)*O//groups)
                ii=slice(g*I//groups,(g+1)*I//groups)
                block=np.einsum('bohw,oi->bihw',v[:,oo][:,:,ys][:,:,:,xs],K[oo,:,dy,dx],optimize=True)
                ans[:,ii,yy[ys,None],xx[xs]]=ans[:,ii,yy[ys,None],xx[xs]]+block
    return ans
def normalize(v):
    return v/(np.sqrt(np.mean(v*v,axis=tuple(range(1,v.ndim)),keepdims=True))+1e-20)
F=w["fc2_w"]; H=w["fc1_w"]
outs={}
for mode in ["linear","clipped","positive_head"]:
    if mode=="positive_head": q=np.maximum(F-F.mean(0),0)@H
    else: q=(F-F.mean(0))@H
    if mode!="linear": q=np.maximum(q,0)
    v=np.zeros((12,128,8,8)); v[:,:,3:5,3:5]=q[:,:,None,None]/4
    for k,hw,pad,st,di,gr in [(6,(8,8),(3,0),1,1,1),(5,(8,8),(0,3),1,1,1),(4,(8,8),(1,1),1,1,4)]:
        r=transpose_weight(v,w[f"conv{k}_w"],hw,st,pad,di,gr)
        if k==4:r+=v
        v=normalize(r)
        if mode!="linear": v=np.maximum(v,0)
    v=v.repeat(2,axis=2).repeat(2,axis=3)/4
    for k,hw,pad,st,di in [(3,(16,16),(2,2),1,2),(2,(32,32),(2,1),2,1),(1,(64,64),(1,2),2,1)]:
        v=normalize(transpose_weight(v,w[f"conv{k}_w"],hw,st,pad,di,1))
        if mode!="linear" and k>1:v=np.maximum(v,0)
    outs[mode]=v
    print("\n",mode)
    for u in range(12):
        t=v[u]; smooth=gaussian_filter(t,(0,3,3))
        c=smooth[:,20:44,20:44].mean((1,2))
        e=smooth.mean((1,2))
        print(u,"center RGB",np.round(c,3),"all RGB",np.round(e,3),
              "smooth RMS",round(np.sqrt(np.mean(smooth*smooth)),3))
np.savez("/work/transpose_templates.npz",**outs)
# Save the transpose operation as reusable code, with no network forward implementation.
import inspect
# Definitions are retained here by copying the block's mathematical results instead of source.
