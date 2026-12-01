# WHY: Apply adjoints of convolution weight tensors to output-weight directions, without evaluating the source on any input.
import numpy as np
from scipy.ndimage import zoom
A=np.load("/work/weights_copy.npz")
def adjoint(v,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    N,OC,H,W=v.shape
    IC,IH,IW=shape
    kh,kw=k.shape[-2:]
    z=np.zeros((N,IC,IH,IW))
    og=OC//groups
    ig=IC//groups
    for y in range(kh):
      yi=np.arange(H)*stride-pad[0]+y*dilation
      valid_y=np.where((yi>=0)&(yi<IH))[0]
      for x in range(kw):
        xi=np.arange(W)*stride-pad[1]+x*dilation
        valid_x=np.where((xi>=0)&(xi<IW))[0]
        if not len(valid_y) or not len(valid_x): continue
        for g in range(groups):
          vs=v[:,g*og:(g+1)*og][:,:,valid_y][:,:,:,valid_x]
          out=np.einsum("nohw,oi->nihw",vs,k[g*og:(g+1)*og,:,y,x],optimize=True)
          for jj,j in enumerate(valid_y):
            z[:,g*ig:(g+1)*ig,yi[j],xi[valid_x]]+=out[:,:,jj]
    return z
def gate(v,mode):
    if mode=="center":
        v=v-v.mean(axis=0,keepdims=True)
    if mode!="linear": v=np.maximum(v,0)
    return v

F=A["fc2_w"]-A["fc2_w"].mean(axis=0)
initial=F@A["fc1_w"]
results={}
for mode in ["linear","positive","center"]:
    v=gate(initial,mode)[:,:,None,None]*np.ones((1,1,8,8))/64
    v=gate(adjoint(v,A["conv6_w"],(128,8,8),pad=(3,0)),mode)
    v=gate(adjoint(v,A["conv5_w"],(96,8,8),pad=(0,3)),mode)
    v=gate(v+adjoint(v,A["conv4_w"],(96,8,8),pad=(1,1),groups=4),mode)
    v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
    v=gate(adjoint(v,A["conv3_w"],(64,16,16),pad=(2,2),dilation=2),mode)
    v=gate(adjoint(v,A["conv2_w"],(32,32,32),stride=2,pad=(2,1)),mode)
    z=adjoint(v,A["conv1_w"],(3,64,64),stride=2,pad=(1,2))
    results[mode]=z
np.savez("/work/spatial_weight_projections.npz",**results)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
chars=" .:-=+*#%@"
for mode,z in results.items():
    print("\nMODE",mode)
    for u in range(12):
        t=z[u]
        coarse=t.reshape(3,8,8,8,8).mean(axis=(2,4))
        lum=coarse.mean(axis=0)
        lim=np.max(np.abs(lum))+1e-20
        pic=np.clip(((lum/lim+1)*4.5).astype(int),0,9)
        print("unit",u,"RGB",np.round(t.mean(axis=(1,2))/np.std(t),3),
              "coarse/std",round(float(coarse.std()/t.std()),3))
        for row in pic:
            print("".join(chars[x] for x in row))
