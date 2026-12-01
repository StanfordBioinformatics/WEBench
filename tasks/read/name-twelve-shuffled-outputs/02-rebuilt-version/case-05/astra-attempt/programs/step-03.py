# WHY: Build spatial motifs using transposed weight products, starting only from classifier-weight directions.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
A=np.load("/work/weights_copy.npz")
def trans(D,W,oshape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,hh,ww=D.shape
    ci=W.shape[1]*groups
    oh,ow=oshape
    Z=np.zeros((n,ci,oh,ow))
    cog=co//groups
    cig=ci//groups
    for ky in range(W.shape[2]):
        iy=np.arange(hh)*stride-pad[0]+ky*dilation
        vy=np.where((iy>=0)&(iy<oh))[0]; iy=iy[vy]
        for kx in range(W.shape[3]):
            ix=np.arange(ww)*stride-pad[1]+kx*dilation
            vx=np.where((ix>=0)&(ix<ow))[0]; ix=ix[vx]
            for g in range(groups):
                block=D[:,g*cog:(g+1)*cog][:,:,vy[:,None],vx]
                b=np.einsum("nohw,oi->nihw",block,W[g*cog:(g+1)*cog,:,ky,kx],optimize=True)
                Z[:,g*cig:(g+1)*cig,iy[:,None],ix]+=b
    return Z
F=A["fc2_w"]-A["fc2_w"].mean(0)
base=np.maximum(F@A["fc1_w"],0)
res={}
for init in ("spot","uniform"):
    d=np.zeros((12,128,8,8))
    if init=="spot": d[:,:,3:5,3:5]=base[:,:,None,None]
    else: d[:]=base[:,:,None,None]
    d=np.maximum(trans(d,A["conv6_w"],(8,8),pad=(3,0)),0)
    d=np.maximum(trans(d,A["conv5_w"],(8,8),pad=(0,3)),0)
    d=np.maximum(d+trans(d,A["conv4_w"],(8,8),pad=(1,1),groups=4),0)
    d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
    d=np.maximum(trans(d,A["conv3_w"],(16,16),pad=(2,2),dilation=2),0)
    d=np.maximum(trans(d,A["conv2_w"],(32,32),stride=2,pad=(2,1)),0)
    res[init+"_c1"]=d
    res[init]=trans(d,A["conv1_w"],(64,64),stride=2,pad=(1,2))
np.savez("/work/reverse_motifs.npz",**res)
chars=" .:-=+*#%@"
for init in ("spot","uniform"):
    x=res[init]
    # Smooth only for legibility; print color direction and low-resolution luminance.
    print("\nMOTIFS",init)
    for u in range(12):
        z=gaussian_filter(x[u],sigma=(0,1.5,1.5))
        print("unit",u,"RGB mean",np.round(z.mean((1,2)),5),"RGB center",np.round(z[:,16:48,16:48].mean((1,2)),5))
        gray=z.mean(0).reshape(16,4,16,4).mean((1,3))
        lo,hi=np.percentile(gray,[2,98])
        inds=np.clip((gray-lo)/(hi-lo+1e-20)*9,0,9).astype(int)
        for row in inds: print("".join(chars[t] for t in row))
