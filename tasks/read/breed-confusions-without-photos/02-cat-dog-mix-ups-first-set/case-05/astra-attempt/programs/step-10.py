# WHY: Form spatially resolved reverse weight directions, using matrix adjoints and optional positive-part projections only; no input is passed through the network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
def adjoint(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    # d is a weight-derived direction, not a hidden activation.
    batch,cout,oh,ow=d.shape
    cin,H,WW=shape; kh,kw=k.shape[2:]
    z=np.zeros((batch,cin,H,WW))
    for gy in range(kh):
        iy=np.arange(oh)*stride-pad[0]+gy*dilation
        oy=np.where((iy>=0)&(iy<H))[0]; yy=iy[oy]
        for gx in range(kw):
            ix=np.arange(ow)*stride-pad[1]+gx*dilation
            ox=np.where((ix>=0)&(ix<WW))[0]; xx=ix[ox]
            for group in range(groups):
                so=slice(group*cout//groups,(group+1)*cout//groups)
                si=slice(group*cin//groups,(group+1)*cin//groups)
                v=np.einsum("bohw,oi->bihw",d[:,so][:,:,oy][:,:,:,ox],k[so,:,gy,gx],optimize=True)
                z[:,si,yy[:,None],xx[None,:]]+=v
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
saved={}
for mode in ["linear","positive","contrast_positive","positive_rownorm","contrast_positive_rownorm"]:
    d=A.copy()
    if "positive" in mode:d=np.maximum(d,0)
    d=d@W["fc1_w"]
    if "positive" in mode:d=np.maximum(d,0)
    d=np.broadcast_to(d[:,:,None,None],(8,128,8,8)).copy()/64
    for l,shape,stride,pad,dil,groups in [
        (6,(128,8,8),1,(3,0),1,1),
        (5,(96,8,8),1,(0,3),1,1),
        (4,(96,8,8),1,(1,1),1,4),
        (3,(64,16,16),1,(2,2),2,1),
        (2,(32,32,32),2,(2,1),1,1)]:
        if l==3:d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
        k=W[f"conv{l}_w"].copy()
        if "rownorm" in mode:k/=np.linalg.norm(k.reshape(k.shape[0],-1),axis=1)[:,None,None,None]
        z=adjoint(d,k,shape,stride,pad,dil,groups)
        if l==4:z+=d
        if "contrast" in mode:z-=z.mean(0,keepdims=True)
        if "positive" in mode:z=np.maximum(z,0)
        d=z/(np.linalg.norm(z.reshape(8,-1),axis=1)[:,None,None,None]+1e-12)
    coeff=d.sum((2,3)); coeff-=coeff.mean(0,keepdims=True)
    coeff/=np.linalg.norm(coeff,axis=1,keepdims=True)
    print(mode,"first-layer descriptors [warm green bright texture]\n",coeff@(desc/np.linalg.norm(desc,axis=0)))
    pixels=adjoint(d,W["conv1_w"],(3,64,64),2,(1,2))
    pixels-=pixels.mean(0,keepdims=True)
    pixels/=np.linalg.norm(pixels.reshape(8,-1),axis=1)[:,None,None,None]
    print("mean RGB weight direction\n",pixels.mean((2,3))*100)
    saved[mode+"_coeff"]=coeff
    saved[mode+"_pixels"]=pixels
np.savez("/work/spatial_reverse_directions.npz",**saved)
