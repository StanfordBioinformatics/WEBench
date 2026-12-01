# WHY: Form weight-derived spatial templates by adjoint kernel contractions, without any input image or forward activations.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
A=np.load("/work/source_weights.npz")
labels=np.load("/work/weight_clusters.npz")["labels"]

def adjoint_kernel(t, w, stride=1, dilation=1, groups=1):
    # Contract an output-channel coefficient tensor with convolution weights.
    no, ni, kh, kw=w.shape
    h=(t.shape[1]-1)*stride+(kh-1)*dilation+1
    wd=(t.shape[2]-1)*stride+(kw-1)*dilation+1
    out=np.zeros((ni*groups,h,wd))
    opg=no//groups
    for gr in range(groups):
        sub=t[gr*opg:(gr+1)*opg]
        for r in range(kh):
            for c in range(kw):
                z=np.einsum("oi,ohw->ihw",w[gr*opg:(gr+1)*opg,:,r,c],sub,optimize=True)
                out[gr*ni:(gr+1)*ni,r*dilation:r*dilation+stride*(sub.shape[1]-1)+1:stride,
                    c*dilation:c*dilation+stride*(sub.shape[2]-1)+1:stride] += z
    return out

def template(direction):
    t=direction[:,None,None]
    t=np.maximum(0,adjoint_kernel(t,A["conv6_w"]))
    t=np.maximum(0,adjoint_kernel(t,A["conv5_w"]))
    residual=np.pad(t,((0,0),(1,1),(1,1)))
    t=np.maximum(0,residual+adjoint_kernel(t,A["conv4_w"],groups=4))
    # Even spreading is a fixed weight-template convention, not a max-pool evaluation.
    t=np.repeat(np.repeat(t,2,axis=1),2,axis=2)/4
    t=np.maximum(0,adjoint_kernel(t,A["conv3_w"],dilation=2))
    t=np.maximum(0,adjoint_kernel(t,A["conv2_w"],stride=2))
    return adjoint_kernel(t,A["conv1_w"],stride=2)

def show(img):
    img=gaussian_filter(img,1.8)
    img=zoom(img,(20/img.shape[0],20/img.shape[1]),order=1)
    img/=max(np.max(np.abs(img)),1e-12)
    chars=" .:-=+*#%@"
    for row in img:
        print("".join(chars[int(np.clip((x+1)*.5*(len(chars)-1),0,len(chars)-1))] for x in row))
templates={}
for k in [2,6,8,13,16,17]:
    ids=np.where(labels==k)[0]
    direction=np.zeros(128); direction[ids]=1/len(ids)
    t=template(direction)
    templates[str(k)]=t
    print("\nCLUSTER",k,"RGB integrals",np.round(t.sum(axis=(1,2)),2))
    print("Luminance template (dark = negative, light = positive):")
    show(t.mean(axis=0))
    print("red-minus-blue template:")
    show(t[0]-t[2])
np.savez("/work/weight_templates.npz",**templates)
