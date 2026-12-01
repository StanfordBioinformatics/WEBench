# WHY: Form spatial adjoint-weight templates from classifier rows, retaining
# convolution geometry. No input is passed through the source network.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
def adjoint(v, w, hw, stride=1, padding=(0,0), dilation=1, groups=1):
    n,co,ho,wo=v.shape
    _,ci,kh,kw=w.shape
    h,wid=hw
    z=np.zeros((n,ci*groups,h,wid))
    for g in range(groups):
        vg=v[:,g*(co//groups):(g+1)*(co//groups)]
        wg=w[g*(co//groups):(g+1)*(co//groups)]
        for a in range(kh):
            yy=np.arange(ho)*stride-padding[0]+a*dilation
            iy=np.flatnonzero((yy>=0)&(yy<h))
            for b in range(kw):
                xx=np.arange(wo)*stride-padding[1]+b*dilation
                ix=np.flatnonzero((xx>=0)&(xx<wid))
                if len(iy)==0 or len(ix)==0: continue
                t=np.einsum("nohw,oi->nihw",vg[:,:,iy[:,None],ix],wg[:,:,a,b],optimize=True)
                z[:,g*ci:(g+1)*ci,yy[iy,None],xx[ix]]+=t
    return z
def norm(v):
    return v/np.maximum(np.sqrt(np.mean(v*v,axis=tuple(range(1,v.ndim)),keepdims=True)),1e-20)
def backtemplates(W,seed="uniform",rownorm=False):
    cw={}
    for i in range(1,7):
        w=np.array(W[f"conv{i}_w"])
        if rownorm:
            w=w/np.maximum(np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)[:,None,None,None],1e-20)
        cw[i]=w
    a=np.array(W["fc2_w"])
    a-=a.mean(axis=0)
    q=np.maximum(a@W["fc1_w"],0)
    v=np.zeros((12,128,8,8))
    if seed=="uniform": v[:]=q[:,:,None,None]
    else: v[:,:,3:5,3:5]=q[:,:,None,None]
    out={}
    v=norm(np.maximum(adjoint(v,cw[6],(8,8),padding=(3,0)),0));out["conv5"]=v
    v=norm(np.maximum(adjoint(v,cw[5],(8,8),padding=(0,3)),0));out["conv4"]=v
    v=norm(np.maximum(v+adjoint(v,cw[4],(8,8),padding=(1,1),groups=4),0))
    v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
    v=norm(np.maximum(adjoint(v,cw[3],(16,16),padding=(2,2),dilation=2),0));out["conv2"]=v
    v=norm(np.maximum(adjoint(v,cw[2],(32,32),stride=2,padding=(2,1)),0));out["conv1"]=v
    v=norm(adjoint(v,cw[1],(64,64),stride=2,padding=(1,2)));out["rgb"]=v
    return out
'''
Path("/work/backweight.py").write_text(code)
exec(code)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
allout={}
for seed in ["uniform","center"]:
    for rn in [False,True]:
        out=backtemplates(W,seed,rn)
        tag=seed+("_norm" if rn else "_raw")
        allout.update({tag+"_"+k:v for k,v in out.items()})
        rgb=out["rgb"]
        print(tag,"RGB means:\n",rgb.mean(axis=(2,3)))
        print(tag,"RGB spatial SD:\n",rgb.std(axis=(2,3)))
        print(tag,"conv1 channel mean:\n",np.round(out["conv1"].mean(axis=(2,3)),2))
np.savez("/work/spatial_templates.npz",**allout)
print("Weight-adjoint grayscale maps, center seed, raw weights:")
rgb=allout["center_raw_rgb"]
small=rgb.mean(axis=1).reshape(12,16,4,16,4).mean(axis=(2,4))
chars=np.array(list(" .:-=+*#%@"))
for u in range(12):
    a=small[u]; a=(a-a.min())/max(np.ptp(a),1e-12)
    print("UNIT",u)
    for row in chars[np.minimum((a*10).astype(int),9)]:
        print("".join(row))
