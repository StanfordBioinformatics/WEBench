# WHY: Form signed spatial weight products, separating central and peripheral contributions.
# All starting directions come from head weights; no image is supplied or evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def tw(z,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,ho,wo=z.shape
    cin,hi,wi=shape
    y=np.zeros((n,cin,hi,wi))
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
H=np.asarray(W["fc2_w"],float).copy()
for group in [[0,3,5,6],[1,2,4,7]]: H[group]-=H[group].mean(0)
A=H@W["fc1_w"]
results={}
for seed in ["center","uniform"]:
    z=np.zeros((8,128,8,8))
    if seed=="center": z[:,:,3:5,3:5]=A[:,:,None,None]/4
    else: z[:]=A[:,:,None,None]/64
    z=tw(z,W["conv6_w"],(128,8,8),pad=(3,0))
    z=tw(z,W["conv5_w"],(96,8,8),pad=(0,3))
    z=z+.5*tw(z,W["conv4_w"],(96,8,8),pad=(1,1),groups=4)
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=tw(z,W["conv3_w"],(64,16,16),pad=(2,2),dilation=2)
    z=tw(z,W["conv2_w"],(32,32,32),stride=2,pad=(2,1))
    x=tw(z,W["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    results[seed]=x
    x=x/np.linalg.norm(x.reshape(8,-1),axis=1)[:,None,None,None]
    print("Seed",seed)
    for a,b in [(0,64),(8,56),(16,48),(24,40)]:
        print("RGB sums square",a,b,"\n",x[:,:,a:b,a:b].sum((2,3)))
    print("Center-minus-periphery average RGB, scaled by 1024\n",
          (x[:,:,16:48,16:48].mean((2,3)) -
          (x.sum((2,3))-x[:,:,16:48,16:48].sum((2,3)))/3072)*1024)
    coarse=x.reshape(8,3,8,8,8,8).sum((3,5))
    for j in range(8):
        print("unit",j,"coarse warmth (R-B)\n",np.round(coarse[j,0]-coarse[j,2],2))
np.savez("/work/signed_spatial_paths.npz",**results)
