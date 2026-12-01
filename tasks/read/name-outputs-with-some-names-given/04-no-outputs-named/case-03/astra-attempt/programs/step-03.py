# WHY: Inspect spatial structure in backward weight products without running the source network.
import numpy as np
from scipy.ndimage import gaussian_filter
D=np.load("/work/weights.npz")
def adj(z,w,shape,stride=1,pad=(0,0),dil=1,groups=1):
    n,co,ho,wo=z.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    og=co//groups; ig=ci//groups
    for ky in range(w.shape[2]):
        yy=np.arange(ho)*stride-pad[0]+ky*dil
        vy=np.where((yy>=0)&(yy<hi))[0]
        for kx in range(w.shape[3]):
            xx=np.arange(wo)*stride-pad[1]+kx*dil
            vx=np.where((xx>=0)&(xx<wi))[0]
            for g in range(groups):
                a=z[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx]
                b=w[g*og:(g+1)*og,:,ky,kx]
                t=np.einsum("nohw,oi->nihw",a,b,optimize=True)
                for iy,y in enumerate(yy[vy]):
                    out[:,g*ig:(g+1)*ig,y,xx[vx]]+=t[:,:,iy,:].transpose(2,0,1)
    return out

F=D["fc2_w"]-D["fc2_w"].mean(0)
results={}
for seed in ["center","uniform"]:
    z=np.maximum(F,0)@D["fc1_w"]
    z=np.maximum(z,0)
    s=np.zeros((8,8))
    if seed=="center": s[3:5,3:5]=.25
    else: s[:]=1/64
    z=z[:,:,None,None]*s
    z=adj(z,D["conv6_w"],(128,8,8),pad=(3,0))
    z=np.maximum(z,0)
    z=adj(z,D["conv5_w"],(96,8,8),pad=(0,3))
    z=np.maximum(z,0)
    z=z+adj(z,D["conv4_w"],(96,8,8),pad=(1,1),groups=4)
    z=np.maximum(z,0)
    z=np.repeat(np.repeat(z,2,2),2,3)/4
    z=adj(z,D["conv3_w"],(64,16,16),pad=(2,2),dil=2)
    z=np.maximum(z,0)
    z=adj(z,D["conv2_w"],(32,32,32),stride=2,pad=(2,1))
    z=np.maximum(z,0)
    z=adj(z,D["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    results[seed]=z
np.savez("/work/spatial_coeffs.npz",**results)
chars=" .:-=+*#%@"
for seed,z in results.items():
    b=gaussian_filter(z,sigma=(0,0,2,2))[:,:,::4,::4]
    print("\nSEED",seed,"RGB average",np.round(b.mean((2,3)),4))
    b=b/(np.sqrt((b*b).mean((1,2,3),keepdims=True))+1e-20)
    b=b-b.mean(0,keepdims=True)
    for u in range(12):
        lum=b[u].mean(0)
        scl=max(np.max(np.abs(lum)),1e-10)
        inds=np.clip(np.rint((lum/scl+1)*4.5),0,9).astype(int)
        print("unit",u,"RGB contrast",np.round(b[u].mean((1,2)),3))
        print("\n".join("".join(chars[v] for v in row) for row in inds))
