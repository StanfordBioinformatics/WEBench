# WHY: Form spatial, weight-only backward templates; no input is passed through the network.
import numpy as np
A=np.load("/work/weights_copy.npz")
def transpose_weights(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=d.shape
    ci=k.shape[1]*groups
    hi,wi=shape
    z=np.zeros((n,ci,hi,wi))
    cg=co//groups; ig=ci//groups
    for y in range(k.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+y*dilation
        oy=np.flatnonzero((ys>=0)&(ys<hi)); iy=ys[oy]
        for x in range(k.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+x*dilation
            ox=np.flatnonzero((xs>=0)&(xs<wi)); ix=xs[ox]
            for g in range(groups):
                u=d[:,g*cg:(g+1)*cg][:,:,oy][:,:,:,ox]
                v=np.einsum("nohw,oi->nihw",u,k[g*cg:(g+1)*cg,:,y,x],optimize=True)
                z[:,g*ig:(g+1)*ig,iy[:,None],ix[None,:]]+=v
    return z
F=A["fc2_w"]; H=A["fc1_w"]
templates={}
for mode in ["signed","guided"]:
    d=(F-F.mean(0))@H
    if mode=="guided":d=np.maximum(d,0)
    yy,xx=np.mgrid[:8,:8]
    spatial=np.exp(-((xx-3.5)**2+(yy-3.5)**2)/4)
    d=d[:,:,None,None]*spatial
    for i,shape,stride,pad,dilation,groups in [
        (6,(8,8),1,(3,0),1,1),
        (5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),
        (3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),
        (1,(64,64),2,(1,2),1,1)]:
        if i==3:d=np.repeat(np.repeat(d,2,2),2,3)/4
        z=transpose_weights(d,A[f"conv{i}_w"],shape,stride,pad,dilation,groups)
        if i==4:z+=d
        d=z
        if mode=="guided" and i>1:d=np.maximum(d,0)
    templates[mode]=d
    print("\nTEMPLATE",mode)
    print("RGB total",np.round(d.sum((2,3))/np.linalg.norm(d.reshape(8,-1),axis=1)[:,None],3))
    for q in [[0,3,5,6],[1,2,4,7]]:
        t=d[q]-d[q].mean(0)
        print("quad",q,"RGB contrasts",
              np.round(t.sum((2,3))/np.linalg.norm(t.reshape(4,-1),axis=1)[:,None],3))
        for j,v in zip(q,t):
            small=v.reshape(3,8,8,8,8).mean((2,4))
            norms=np.sqrt(np.mean(small*small))
            print("unit",j,"8x8 red-minus-blue template")
            print(np.round((small[0]-small[2])/norms,1))
np.savez("/work/spatial_templates.npz",**templates)
