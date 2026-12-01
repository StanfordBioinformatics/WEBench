# WHY: Backproject directions derived from classifier weights through transposed weight operators.
# These are parameter visualizations, not forward evaluations or activations for an image.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def transpose_weights(z,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,ho,wo=z.shape
    cin,hi,wi=shape
    y=np.zeros((n,cin,hi,wi),dtype=float)
    co=cout//groups; ci=cin//groups
    for r in range(k.shape[2]):
        hh=np.arange(ho)*stride-pad[0]+r*dilation
        ih=np.flatnonzero((hh>=0)&(hh<hi))
        for s in range(k.shape[3]):
            ww=np.arange(wo)*stride-pad[1]+s*dilation
            iw=np.flatnonzero((ww>=0)&(ww<wi))
            if not len(ih) or not len(iw): continue
            for g in range(groups):
                zz=z[:,g*co:(g+1)*co][:,:,ih][:,:,:,iw]
                a=np.einsum("oc,nohw->nchw",k[g*co:(g+1)*co,:,r,s],zz,optimize=True)
                for ii,h in enumerate(hh[ih]):
                    y[:,g*ci:(g+1)*ci,h,ww[iw]]+=a[:,:,ii,:]
    return y
def positive_normalize(z):
    z=np.maximum(z,0)
    return z/np.maximum(np.linalg.norm(z.reshape(len(z),-1),axis=1)[:,None,None,None],1e-12)
H=np.asarray(W["fc2_w"],float).copy()
for group in [[0,3,5,6],[1,2,4,7]]:
    H[group]-=H[group].mean(0)
start=np.maximum(H@W["fc1_w"],0)
results={}
for seed in ["center","uniform"]:
    z=np.zeros((8,128,8,8))
    if seed=="center":
        z[:,:,3:5,3:5]=start[:,:,None,None]/4
    else:
        z[:]=start[:,:,None,None]/64
    z=positive_normalize(transpose_weights(z,W["conv6_w"],(128,8,8),pad=(3,0)))
    z=positive_normalize(transpose_weights(z,W["conv5_w"],(96,8,8),pad=(0,3)))
    z=positive_normalize(z+transpose_weights(z,W["conv4_w"],(96,8,8),pad=(1,1),groups=4))
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=positive_normalize(transpose_weights(z,W["conv3_w"],(64,16,16),pad=(2,2),dilation=2))
    z=positive_normalize(transpose_weights(z,W["conv2_w"],(32,32,32),stride=2,pad=(2,1)))
    x=transpose_weights(z,W["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    results[seed]=x
    print(seed,"RGB sums",np.round(x.sum((2,3)),3))
    print(seed,"RGB central sums",np.round(x[:,:,16:48,16:48].sum((2,3)),3))
np.savez("/work/backprojections.npz",**results)
ramp=" .:-=+*#%@"
for j,x in enumerate(results["center"]):
    a=x.mean(0).reshape(32,2,32,2).mean((1,3))
    lo,hi=np.percentile(a,[2,98])
    q=np.clip(((a-lo)/(hi-lo)*9).astype(int),0,9)
    print("Unit",j,"luminance weight backprojection")
    for row in q:
        print("".join(ramp[v] for v in row))
