# WHY: Form spatial transpose-weight contractions from the class rows, preserving filter layout.
# No image is supplied to or evaluated by the classifier, and no forward activations are computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def adjoint(z,k,out_hw,stride=1,pad=(0,0),dil=1,groups=1):
    b,oc,hh,ww=z.shape
    _,icg,kh,kw=k.shape
    H,Wd=out_hw
    ans=np.zeros((b,icg*groups,H,Wd))
    ocg=oc//groups
    for iy in range(kh):
        yy=np.arange(hh)*stride-pad[0]+iy*dil
        ysel=np.flatnonzero((yy>=0)&(yy<H))
        for ix in range(kw):
            xx=np.arange(ww)*stride-pad[1]+ix*dil
            xsel=np.flatnonzero((xx>=0)&(xx<Wd))
            for g in range(groups):
                block=np.einsum("bohw,oi->bihw",
                    z[:,g*ocg:(g+1)*ocg][:,:,ysel][:,:,:,xsel],
                    k[g*ocg:(g+1)*ocg,:,iy,ix],optimize=True)
                for hidx,h in enumerate(yy[ysel]):
                    ans[:,g*icg:(g+1)*icg,h,xx[xsel]]+=block[:,:,hidx,:]
    return ans
def norm(z):
    return z/np.maximum(np.sqrt((z*z).sum(axis=(1,2,3),keepdims=True)),1e-15)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
head=F@W["fc1_w"]
templates={}
early={}
for mode in ["linear","positive","contrastive"]:
    z=np.broadcast_to(head[:,:,None,None],(12,128,8,8)).copy()
    for n in [6,5,4,3,2,1]:
        if n==3:
            z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
        if mode=="contrastive":
            z=z-z.mean(axis=0,keepdims=True)
        if mode!="linear": z=np.maximum(z,0)
        if n==1: early[mode]=z.sum(axis=(2,3))
        if n==6: z=adjoint(z,W["conv6_w"],(8,8),pad=(3,0))
        elif n==5: z=adjoint(z,W["conv5_w"],(8,8),pad=(0,3))
        elif n==4: z=z+adjoint(z,W["conv4_w"],(8,8),pad=(1,1),groups=4)
        elif n==3: z=adjoint(z,W["conv3_w"],(16,16),pad=(2,2),dil=2)
        elif n==2: z=adjoint(z,W["conv2_w"],(32,32),stride=2,pad=(2,1))
        else: z=adjoint(z,W["conv1_w"],(64,64),stride=2,pad=(1,2))
        z=norm(z)
    templates[mode]=z
    print("\n",mode,"RGB mean scaled x1000\n",1000*z.mean(axis=(2,3)))
    print("RGB central 32 mean scaled x1000\n",1000*z[:,:,16:48,16:48].mean(axis=(2,3)))
    print("spatial grayscale sketches (unit numbers)")
    chars=" .:-=+*#%@"
    for u in [1,2,4,6,8,10,11]:
        im=z[u].mean(axis=0).reshape(16,4,16,4).mean(axis=(1,3))
        lo,hi=np.quantile(im,[.05,.95])
        q=np.clip(((im-lo)/(hi-lo+1e-15)*9).astype(int),0,9)
        print("UNIT",u)
        print("\n".join("".join(chars[v] for v in row) for row in q))
np.savez("/work/spatial_weight_templates.npz",**templates)
np.savez("/work/spatial_channel_signatures.npz",**early)
