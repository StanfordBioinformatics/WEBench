# WHY: Form spatial transpose-products of weight-derived class directions, without a forward pass or input optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
def transpose_coeff(a,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    b=np.zeros((a.shape[0],shape[0],shape[1],shape[2]))
    og=k.shape[0]//groups; ig=k.shape[1]
    for dy in range(k.shape[2]):
        yy=np.arange(a.shape[2])*stride-pad[0]+dy*dilation
        vy=np.flatnonzero((yy>=0)&(yy<shape[1]))
        for dx in range(k.shape[3]):
            xx=np.arange(a.shape[3])*stride-pad[1]+dx*dilation
            vx=np.flatnonzero((xx>=0)&(xx<shape[2]))
            if not len(vy) or not len(vx): continue
            for g in range(groups):
                z=np.einsum("bohw,oi->bihw",a[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx],
                            k[g*og:(g+1)*og,:,dy,dx],optimize=True)
                for iy,y in enumerate(yy[vy]):
                    b[:,g*ig:(g+1)*ig,y,xx[vx]] += z[:,:,iy,:].transpose(2,0,1)
    return b
# Save reusable, purely backward weight-operation code.
import inspect
# Explicit copy of this helper's source from this block file.
src=open("/work/_block.py").read()
open("/work/transpose_coeff.py","w").write(src[src.index("import numpy"):src.index("# Save reusable")])
F=np.array(W["fc2_w"])
for ids in [[0,1,3,7],[2,4,5,6]]:
    F[ids]-=F[ids].mean(axis=0)
for mode in ["linear","guided"]:
    t=F.copy()
    if mode=="guided": t=np.maximum(t,0)
    t=t@W["fc1_w"]
    if mode=="guided": t=np.maximum(t,0)
    t=np.broadcast_to(t[:,:,None,None],(8,128,8,8)).copy()/64
    for i,sh,pad,grp in [(6,(128,8,8),(3,0),1),(5,(96,8,8),(0,3),1),
                         (4,(96,8,8),(1,1),4)]:
        old=t.copy()
        t=transpose_coeff(t,np.array(W[f"conv{i}_w"]),sh,pad=pad,groups=grp)
        if i==4: t+=old
        if mode=="guided": t=np.maximum(t,0)
    t=np.repeat(np.repeat(t,2,2),2,3)/4
    t=transpose_coeff(t,np.array(W["conv3_w"]),(64,16,16),pad=(2,2),dilation=2)
    if mode=="guided": t=np.maximum(t,0)
    t=transpose_coeff(t,np.array(W["conv2_w"]),(32,32,32),stride=2,pad=(2,1))
    if mode=="guided": t=np.maximum(t,0)
    t=transpose_coeff(t,np.array(W["conv1_w"]),(3,64,64),stride=2,pad=(1,2))
    np.save("/work/spatial_"+mode+".npy",t)
    print(mode)
    for j in range(8):
        z=t[j]/np.sqrt(np.mean(t[j]**2))
        low=gaussian_filter(z,(0,4,4))
        print(j,"RGB",np.round(z.mean((1,2)),3),
              "center",np.round(low[:,16:48,16:48].mean((1,2)),3),
              "lowfreq RMS",round(np.sqrt(np.mean(low**2)),3))
