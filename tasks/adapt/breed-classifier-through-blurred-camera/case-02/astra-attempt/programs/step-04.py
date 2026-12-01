# WHY: Measure residual filter error and derive per-channel norm preservation using only coefficient Gram matrices.
import numpy as np
z = np.load("/work/source_arrays.npz")
rgb = 0.1*np.eye(3)+0.9*np.ones((3,3))
for alpha in [1.5,2.,2.5,3.]:
    m = np.load(f"/work/metric_a{alpha:.1f}.npz")
    q,g,h = m["Q"],m["G"],m["H"]
    c = np.load(f"/work/inverse_a{alpha:.1f}.npz")
    w = z["conv1_w"].reshape(32,3,15)
    v = c["conv1_w"].reshape(32,3,15)
    def inn(a,M,b):
        return np.einsum("nci,cd,ij,ndj->n",a,rgb,M,b)
    ss, vv, vs = inn(w,q,w),inn(v,g,v),inn(v,h,w)
    scale = np.sqrt(ss/vv)
    residual = np.sqrt(np.maximum(0,1-vs**2/(ss*vv)))
    vn = v*scale[:,None,None]
    out = {k:c[k].copy() for k in c.files}
    out["conv1_w"] = vn.reshape(32,3,3,5)
    np.savez(f"/work/norm_inverse_a{alpha:.1f}.npz",**out)
    print("alpha",alpha,"pooled residual",np.sqrt(np.sum(ss+vv-2*vs)/np.sum(ss)),
          "gain range", (scale.min(),np.median(scale),scale.max()))
    if alpha == 2.:
        print("channel, inverse gain, residual:")
        print(np.column_stack((np.arange(32),scale,residual)))
        np.savez("/work/first_norms.npz",source=ss,inverse=vv,cross=vs,scale=scale,residual=residual)
