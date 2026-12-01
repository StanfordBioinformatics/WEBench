# WHY: Construct spatial coefficient maps by transposing learned weight
# operators. Rectification here transforms coefficients only; there is no
# forward network evaluation, input image, or activation-based optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

code = r'''
import numpy as np
def transpose_kernel(v, w, in_hw, stride=(1,1), padding=(0,0), dilation=(1,1), groups=1):
    n,oc,oh,ow=v.shape
    _,icg,kh,kw=w.shape
    ih,iw=in_hw
    out=np.zeros((n,icg*groups,ih,iw),dtype=np.float64)
    ocg=oc//groups
    for ky in range(kh):
        ys=np.arange(oh)*stride[0]-padding[0]+ky*dilation[0]
        ay=np.flatnonzero((ys>=0)&(ys<ih))
        for kx in range(kw):
            xs=np.arange(ow)*stride[1]-padding[1]+kx*dilation[1]
            ax=np.flatnonzero((xs>=0)&(xs<iw))
            if not len(ay) or not len(ax): continue
            for g in range(groups):
                sub=v[:,g*ocg:(g+1)*ocg][:,:,ay[:,None],ax]
                coeff=w[g*ocg:(g+1)*ocg,:,ky,kx]
                r=np.einsum("nohw,oi->nihw",sub,coeff,optimize=True)
                out[:,g*icg:(g+1)*icg,ys[ay,None],xs[ax]] += r
    return out

def spatial_maps(W,rectify=True,placement="uniform",center_fc=True):
    f=np.asarray(W["fc2_w"])
    if center_fc: f=f-f.mean(0)
    p=f@W["fc1_w"]
    if rectify: p=np.maximum(p,0)
    yy,xx=np.mgrid[:8,:8]
    if placement=="uniform": space=np.ones((8,8))
    elif placement=="center": space=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/2)
    elif placement=="point":
        space=np.zeros((8,8)); space[3:5,3:5]=1
    space/=space.sum()
    p=p[:,:,None,None]*space
    summaries={}
    for k,hw,st,pad,dil,grp in [
        (6,(8,8),(1,1),(3,0),(1,1),1),
        (5,(8,8),(1,1),(0,3),(1,1),1),
        (4,(8,8),(1,1),(1,1),(1,1),4),
        (3,(16,16),(1,1),(2,2),(2,2),1),
        (2,(32,32),(2,2),(2,1),(1,1),1),
        (1,(64,64),(2,2),(1,2),(1,1),1)]:
        if k==3:
            p=np.repeat(np.repeat(p,2,axis=2),2,axis=3)/4
        r=transpose_kernel(p,np.asarray(W[f"conv{k}_w"]),hw,st,pad,dil,grp)
        if k==4: r=r+p
        if rectify and k!=1: r=np.maximum(r,0)
        p=r
        summaries[k]=p.sum((2,3))
    return p,summaries
'''
Path("/work/weight_maps.py").write_text(code)
exec(code)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
save={}
axes=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]]).T
axes/=np.linalg.norm(axes,axis=0)
for rect in [False,True]:
    for place in ["uniform","center"]:
        p,summ=spatial_maps(W,rect,place)
        key=f"rect{int(rect)}_{place}"
        save[key]=p
        means=p.mean((2,3))
        centered=means-means.mean(0)
        colors=centered@axes
        colors/=np.maximum(np.sqrt((colors**2).mean(0)),1e-12)
        print(key,"coefficient norm",np.linalg.norm(p.reshape(12,-1),axis=1))
        print("Mean coefficient brightness / warmth / green:\n",colors)
        mids=p[:,:,16:48,16:48].mean((2,3))
        contrast=(mids-means)@axes
        contrast-=contrast.mean(0)
        contrast/=np.maximum(np.sqrt((contrast**2).mean(0)),1e-12)
        print("Center-minus-whole coefficient colour contrast:\n",contrast)
        save[key+"_c1"]=summ[2]
np.savez("/work/spatial_weight_maps.npz",**save)
