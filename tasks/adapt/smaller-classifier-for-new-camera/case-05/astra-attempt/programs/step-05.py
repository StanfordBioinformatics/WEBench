# WHY: Recover an RGB centering convention and inspect scale information encoded in folded weights.
import numpy as np
S=np.load("/work/source_weights.npz")
O=np.load("/work/weight_offsets.npz")
w=S["conv1_w"]; b=S["conv1_b"]
yy=np.arange(3)-1; xx=np.arange(5)-2
occ=(1-np.abs(yy)/64)[:,None]*(1-np.abs(xx)/64)[None,:]
A=np.einsum("oihw,hw->oi",w,occ)
m=np.linalg.lstsq(A,-b,rcond=None)[0]
print("standardized RGB offset:",m)
print("RGB offset in [0,1]:",.5+.25*m)
print("relative bias residual:",np.linalg.norm(A@m+b)/np.linalg.norm(b))
s=np.sqrt(2*np.pi)*O["offset1"]
print("first-layer folded scale estimates:",s)
print("scale / row-norm:",s/np.linalg.norm(w.reshape(32,-1),axis=1))
print("offset3/offset4 ratio quantiles:",
      np.quantile(O["offset3"]/O["offset4"],[0,.25,.5,.75,1]))
np.save("/work/rgb_offset.npy",m)
