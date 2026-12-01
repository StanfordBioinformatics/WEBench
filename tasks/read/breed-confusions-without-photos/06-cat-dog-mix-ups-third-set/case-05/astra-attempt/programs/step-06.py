# WHY: Construct backward filter visualizations solely by transposed weight products, not forward network evaluation.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def transpose_filters(D,K,inshape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,oh,ow=D.shape
    ci=K.shape[1]*groups
    ih,iw=inshape
    R=np.zeros((n,ci,ih,iw))
    for ky in range(K.shape[2]):
        ys=np.arange(oh)*stride+ky*dilation-pad[0]
        oy=np.flatnonzero((ys>=0)&(ys<ih)); iy=ys[oy]
        for kx in range(K.shape[3]):
            xs=np.arange(ow)*stride+kx*dilation-pad[1]
            ox=np.flatnonzero((xs>=0)&(xs<iw)); ix=xs[ox]
            if not len(oy) or not len(ox):continue
            for g in range(groups):
                os=slice(g*(cout//groups),(g+1)*(cout//groups))
                ins=slice(g*(ci//groups),(g+1)*(ci//groups))
                V=D[:,os][:,:,oy][:,:,:,ox]
                P=np.einsum("o i,n o h w->n i h w",K[os,:,ky,kx],V,optimize=True)
                R[:,ins,iy[:,None],ix[None,:]]+=P
    return R
A=np.asarray(W["fc2_w"])
saved={}
for mode in ["uniform","central"]:
    D=A@W["fc1_w"]
    D=np.maximum(D,0)
    if mode=="uniform":
        D=np.broadcast_to(D[:,:,None,None],(8,128,8,8)).copy()
    else:
        T=np.zeros((8,8));T[3:5,3:5]=1
        D=D[:,:,None,None]*T
    for i in [6,5,4,3,2,1]:
        if i==4:
            D=np.maximum(D+transpose_filters(D,W["conv4_w"],(8,8),pad=(1,1),groups=4),0)
        else:
            if i==3:D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
            shape={6:(8,8),5:(8,8),3:(16,16),2:(32,32),1:(64,64)}[i]
            pads={6:(3,0),5:(0,3),3:(2,2),2:(2,1),1:(1,2)}[i]
            D=transpose_filters(D,W[f"conv{i}_w"],shape,stride=2 if i<=2 else 1,
                                pad=pads,dilation=2 if i==3 else 1)
            if i>1:D=np.maximum(D,0)
        D/=np.linalg.norm(D.reshape(8,-1),axis=1)[:,None,None,None]+1e-12
    saved[mode]=D
    print(mode,"RGB means",D.mean((2,3)))
    print(mode,"RGB std",D.std((2,3)))
    # Coarse spatial pattern of each filter visualization.
    Q=D.mean(1).reshape(8,32,2,32,2).mean((2,4))
    chars=np.array(list(" .:-=+*#%@"))
    for j in range(8):
        M=Q[j]; lo,hi=np.quantile(M,[.02,.98])
        Z=np.clip(((M-lo)/(hi-lo+1e-15)*9).astype(int),0,9)
        print("\n",mode,"unit",j)
        for row in Z: print("".join(chars[row]))
np.savez("/work/filter_visualizations.npz",**saved)
