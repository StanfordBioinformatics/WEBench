# WHY: Construct spatial matched-filter templates solely by reverse products
# of supplied weights. No forward network computation or behavior-based fitting.
import numpy as np
w=np.load("/work/weights.npz")
def transpose_conv(v, K, shape, stride=1, pad=(0,0), dilation=1, groups=1):
    n,oc,oh,ow=v.shape
    ic,ih,iw=shape
    out=np.zeros((n,ic,ih,iw))
    og=oc//groups; ig=ic//groups
    for ky in range(K.shape[2]):
        ys=np.arange(oh)*stride-pad[0]+ky*dilation
        iy=np.flatnonzero((ys>=0)&(ys<ih))
        for kx in range(K.shape[3]):
            xs=np.arange(ow)*stride-pad[1]+kx*dilation
            ix=np.flatnonzero((xs>=0)&(xs<iw))
            if len(iy)==0 or len(ix)==0: continue
            for g in range(groups):
                vv=v[:,g*og:(g+1)*og][:,:,iy][:,:,:,ix]
                ww=K[g*og:(g+1)*og,:,ky,kx]
                z=np.einsum("oc,nohw->nchw",ww,vv,optimize=True)
                out[:,g*ig:(g+1)*ig,ys[iy,None],xs[None,ix]]+=z
    return out
np.savez("/work/reverse_metadata.npz",head=w["fc2_w"])
D=w["fc2_w"]-w["fc2_w"].mean(axis=0)
D=np.maximum(np.maximum(D,0)@w["fc1_w"],0)
saved={}
for mode in ["uniform","central"]:
    if mode=="uniform":
        v=np.broadcast_to(D[:,:,None,None],(8,128,8,8)).copy()/64
    else:
        v=np.zeros((8,128,8,8)); v[:,:,3:5,3:5]=D[:,:,None,None]/4
    v=np.maximum(transpose_conv(v,w["conv6_w"],(128,8,8),pad=(3,0)),0)
    v=np.maximum(transpose_conv(v,w["conv5_w"],(96,8,8),pad=(0,3)),0)
    v=np.maximum(v+transpose_conv(v,w["conv4_w"],(96,8,8),pad=(1,1),groups=4),0)
    v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
    v=np.maximum(transpose_conv(v,w["conv3_w"],(64,16,16),pad=(2,2),dilation=2),0)
    c1=transpose_conv(v,w["conv2_w"],(32,32,32),stride=2,pad=(2,1))
    saved[mode+"_c1"]=c1
    img=transpose_conv(np.maximum(c1,0),w["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    saved[mode+"_image"]=img
    print(mode,"mean RGB",np.round(img.mean((2,3)),5))
    print(mode,"c1 mean per unit (key filter channels)")
    ids=[0,1,2,4,5,8,9,11,13,14,15,16,19,22,27,28,30,31]
    print("channels",ids)
    print(np.round(c1.mean((2,3))[:,ids],4))
    print(mode,"positive reverse coefficient totals by filter norm quartile")
    cn=np.linalg.norm(w["conv1_w"].reshape(32,-1),axis=1)
    pos=np.maximum(c1,0).sum((2,3))
    for i in range(8):
        print(i,np.round([pos[i,ix].sum() for ix in np.array_split(np.argsort(cn),4)],4))
np.savez("/work/spatial_backprojections.npz",**saved)
