# WHY: Build input-independent spatial templates by transposed weight products.
# No image is passed through the source network.
import numpy as np
from scipy.ndimage import gaussian_filter
A=W
def tr(y,w,ishape,stride=1,pad=(0,0),dilation=1,groups=1):
    b,o,h,ww=y.shape
    ci=w.shape[1]*groups
    x=np.zeros((b,ci,*ishape))
    og=o//groups; ig=ci//groups
    for ky in range(w.shape[2]):
        iy=np.arange(h)*stride-pad[0]+ky*dilation
        vy=np.where((iy>=0)&(iy<ishape[0]))[0]
        for kx in range(w.shape[3]):
            ix=np.arange(ww)*stride-pad[1]+kx*dilation
            vx=np.where((ix>=0)&(ix<ishape[1]))[0]
            for g in range(groups):
                block=y[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx]
                z=np.einsum("oi,boyx->biyx",w[g*og:(g+1)*og,:,ky,kx],block,optimize=True)
                x[:,g*ig:(g+1)*ig,iy[vy,None],ix[vx][None,:]]+=z
    return x
H=A["fc2_w"]-A["fc2_w"].mean(0)
D=H@A["fc1_w"]
templates={}
for mode in ["signed","positive"]:
    y=np.zeros((8,128,8,8))
    y[:,:,3:5,3:5]=D[:,:,None,None]/4
    def filt(v):
        if mode=="positive": v=np.maximum(v,0)
        return v/np.maximum(np.linalg.norm(v.reshape(8,-1),axis=1)[:,None,None,None],1e-15)
    y=tr(filt(y),A["conv6_w"],(8,8),pad=(3,0))
    y=tr(filt(y),A["conv5_w"],(8,8),pad=(0,3))
    y=filt(y)
    y=y+tr(y,A["conv4_w"],(8,8),pad=(1,1),groups=4)
    y=np.repeat(np.repeat(filt(y),2,2),2,3)/4
    y=tr(y,A["conv3_w"],(16,16),pad=(2,2),dilation=2)
    y=tr(filt(y),A["conv2_w"],(32,32),stride=2,pad=(2,1))
    y=tr(filt(y),A["conv1_w"],(64,64),stride=2,pad=(1,2))
    templates[mode]=y
    print(mode,"spatial RGB sums",np.round(y.sum((2,3)),3))
np.savez("/work/spatial_weight_templates.npz",**templates)
# Show only low-frequency contrast, not a claimed preferred photograph.
chars=" .:-=+*#%@"
y=templates["positive"]
for j in range(8):
    z=gaussian_filter(y[j].mean(0),2)[8:56,8:56].reshape(24,2,24,2).mean((1,3))
    z=(z-np.quantile(z,.03))/(np.quantile(z,.97)-np.quantile(z,.03)+1e-15)
    print("UNIT",j)
    for row in np.clip((z*9).astype(int),0,9):
        print("".join(chars[t] for t in row))
