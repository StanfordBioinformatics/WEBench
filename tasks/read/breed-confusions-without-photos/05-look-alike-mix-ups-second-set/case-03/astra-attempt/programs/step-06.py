# WHY: Correct an indexing error in the weight-only spatial coefficient calculation.
p="/work/transpose_coeff.py"
s=open(p).read().replace("z[:,:,iy,:].transpose(2,0,1)","z[:,:,iy,:]")
open(p,"w").write(s)
exec(s)
from scipy.ndimage import gaussian_filter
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
