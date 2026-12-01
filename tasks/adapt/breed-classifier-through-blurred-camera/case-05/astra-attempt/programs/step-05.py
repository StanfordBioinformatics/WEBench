# WHY: Compare coefficient-space errors and conditioning, including luminance-heavy channel weighting.
# These are norms of linear kernels only, not network outputs or activations.
import numpy as np
z=np.load("/work/source_arrays.npz")
m=np.load("/work/projection_metrics.npz")
G,H,O=m["G"],m["H"],m["O"]
w=z["conv1_w"].reshape(32,3,15)
color=.8*np.ones((3,3))+.2*np.eye(3)
importance=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
def inner(a,M,b):
    return np.einsum("icp,pq,idq,cd->i",a,M,b,color,optimize=True)
src=inner(w,O,w)
base=inner(w,G,w)
for lam in [0,1e-6,1e-5,1e-4,1e-3,1e-2]:
    # Tikhonov regularization is centered on the original coefficient tensor.
    T=np.linalg.solve(G+lam*np.eye(15),H+lam*np.eye(15))
    wp=w@T.T
    power=inner(wp,G,wp)
    cross=inner(wp,H,w)
    error=power-2*cross+src
    print("lambda",lam,"relative kernel error",error.sum()/src.sum(),
          "importance-weighted error",np.dot(error,importance**2)/np.dot(src,importance**2),
          "norm ratio",np.linalg.norm(wp)/np.linalg.norm(w))
    if lam==0:
        print("channel: downstream norm, original energy, baseline energy ratio, projected energy ratio, correlation")
        for i in range(32):
            print(i,*(round(float(v),4) for v in
                      [importance[i],src[i],base[i]/src[i],power[i]/src[i],
                       cross[i]/np.sqrt(src[i]*power[i])]))
print("Eigenvalues of G:",np.linalg.eigvalsh(G))
