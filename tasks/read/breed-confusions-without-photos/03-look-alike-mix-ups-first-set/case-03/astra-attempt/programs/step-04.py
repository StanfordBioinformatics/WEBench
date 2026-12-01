# WHY: Back-project weight-derived class directions through convolution adjoints to inspect spatial structure.
import numpy as np
from scipy.ndimage import gaussian_filter
def adj(T,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=T.shape
    ci,hi,wi=shape
    R=np.zeros((n,ci,hi,wi))
    cog=co//groups; cig=ci//groups
    for dy in range(K.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+dy*dilation
        vy=np.where((ys>=0)&(ys<hi))[0]
        for dx in range(K.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+dx*dilation
            vx=np.where((xs>=0)&(xs<wi))[0]
            for group in range(groups):
                os=slice(group*cog,(group+1)*cog)
                ins=slice(group*cig,(group+1)*cig)
                t=T[:,os][:,:,vy[:,None],vx[None,:]]
                u=np.einsum("nohw,oi->nihw",t,K[os,:,dy,dx],optimize=True)
                for iy,y in enumerate(ys[vy]):
                    R[:,ins,y,xs[vx]]+=u[:,:,iy,:].transpose(2,0,1) if False else u[:,:,iy,:]
    return R
D=W["fc2_w"]@W["fc1_w"]
D-=D.mean(0)
for spatial in ("uniform","center"):
    for mode in ("linear","rectified"):
        T=np.zeros((8,128,8,8))
        if spatial=="uniform": T[:]=D[:,:,None,None]/64
        else: T[:,:,3:5,3:5]=D[:,:,None,None]/4
        for i,shape,pad in ((6,(128,8,8),(3,0)),(5,(96,8,8),(0,3))):
            if mode=="rectified": T=np.maximum(T,0)
            T=adj(T,W[f"conv{i}_w"],shape,pad=pad)
        if mode=="rectified": T=np.maximum(T,0)
        T=T+adj(T,W["conv4_w"],(96,8,8),pad=(1,1),groups=4)
        T=np.repeat(np.repeat(T,2,2),2,3)/4
        if mode=="rectified": T=np.maximum(T,0)
        T=adj(T,W["conv3_w"],(64,16,16),pad=(2,2),dilation=2)
        if mode=="rectified": T=np.maximum(T,0)
        T=adj(T,W["conv2_w"],(32,32,32),stride=2,pad=(2,1))
        if mode=="rectified": T=np.maximum(T,0)
        R=adj(T,W["conv1_w"],(3,64,64),stride=2,pad=(1,2))
        np.save(f"/work/adj_{spatial}_{mode}.npy",R)
        print(spatial,mode,"RGB spatial sums, normalized")
        color=R.sum((2,3))
        print(np.round(color/np.linalg.norm(color,axis=1,keepdims=True),3))
        if spatial=="center" and mode=="rectified":
            chars=np.array(list(" .:-=+*#%@"))
            for u in range(8):
                G=gaussian_filter(R[u].sum(0),2)[::2,::2]
                G=(G-np.percentile(G,2))/(np.percentile(G,98)-np.percentile(G,2)+1e-20)
                print("UNIT",u)
                print("\n".join("".join(chars[np.clip((row*9).astype(int),0,9)]) for row in G))
