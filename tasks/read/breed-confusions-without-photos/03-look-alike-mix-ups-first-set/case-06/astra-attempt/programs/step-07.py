# WHY: Inspect localized class-weight templates, preserving spatial structure without running the network.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_transpose import transpose_kernel
w=np.load("/work/source_weights.npz")
F=w["fc2_w"].copy()
groups=([0,1,3,7],[2,4,5,6])
for group in groups: F[group]-=F[group].mean(0)
out={}
for style in ("positive","signed_last","centered"):
    def rect(d):
        if style=="centered":
            for group in groups: d[group]-=d[group].mean(0)
        return np.maximum(d,0)
    h=np.maximum(F@w["fc1_w"],0)
    d=np.zeros((8,128,8,8))
    d[:,:,3:5,3:5]=h[:,:,None,None]/4
    d=rect(transpose_kernel(d,w["conv6_w"],(128,8,8),pad=(3,0)))
    d=rect(transpose_kernel(d,w["conv5_w"],(96,8,8),pad=(0,3)))
    d=rect(d+transpose_kernel(d,w["conv4_w"],(96,8,8),pad=(1,1),groups=4))
    d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
    d=rect(transpose_kernel(d,w["conv3_w"],(64,16,16),pad=(2,2),dilation=2))
    d=transpose_kernel(d,w["conv2_w"],(32,32,32),stride=2,pad=(2,1))
    if style!="signed_last": d=rect(d)
    rgb=transpose_kernel(d,w["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    out[style]=rgb
    print("\nSTYLE",style)
    chars=" .:-=+*#%@"
    for j in range(8):
        z=gaussian_filter(rgb[j].mean(0),3)[::4,::4]
        z=(z-np.quantile(z,.02))/(np.quantile(z,.98)-np.quantile(z,.02)+1e-12)
        z=np.clip((z*9).astype(int),0,9)
        print("unit",j,"low-pass luminance")
        for row in z: print("".join(chars[k] for k in row))
np.savez("/work/local_templates.npz",**out)
