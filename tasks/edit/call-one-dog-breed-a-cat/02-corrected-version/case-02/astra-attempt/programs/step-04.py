# WHY: Build weight-only spatial descriptors by transposed-kernel composition, with positive coefficient projection.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
W = np.load("/work/weights_copy.npz")
groups = np.load("/work/geometry.npz")["conv6_groups"]

def transpose_kernel(D, K, stride=1, dilation=1, groups=1):
    co, ci, kh, kw = K.shape
    h,w = D.shape[-2:]
    X = np.zeros((ci*groups, (h-1)*stride+(kh-1)*dilation+1,
                  (w-1)*stride+(kw-1)*dilation+1))
    for g in range(groups):
        sl = slice(g*(co//groups),(g+1)*(co//groups))
        si = slice(g*ci,(g+1)*ci)
        for y in range(kh):
            for x in range(kw):
                X[si,y*dilation:y*dilation+(h-1)*stride+1:stride,
                     x*dilation:x*dilation+(w-1)*stride+1:stride] += np.einsum("oi,ohw->ihw",K[sl,:,y,x],D[sl], optimize=True)
    return X

def project(D):
    D = np.maximum(D,0)
    return D / max(np.linalg.norm(D), 1e-20)

def descriptor(ii):
    D = np.zeros((128,1,1))
    D[ii,0,0] = 1/len(ii)
    D = project(transpose_kernel(D, W["conv6_w"]))
    D = project(transpose_kernel(D, W["conv5_w"]))
    R = transpose_kernel(D, W["conv4_w"], groups=4)
    R[:,1:-1,1:-1] += D
    D = project(R)
    # Fixed uniform spreading represents the pooling footprint, not an input-dependent max-pool switch.
    D = np.repeat(np.repeat(D,2,axis=1),2,axis=2)/4
    D = project(transpose_kernel(D,W["conv3_w"],dilation=2))
    D = project(transpose_kernel(D,W["conv2_w"],stride=2))
    return transpose_kernel(D,W["conv1_w"],stride=2)

out = np.stack([descriptor(np.flatnonzero(groups==j)) for j in range(1,18)])
np.save("/work/kernel_backprojections.npy",out)
chars = np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for j in range(9):
    D = out[j]
    S = gaussian_filter(D, sigma=(0,2.5,2.5))
    L = zoom(S.mean(axis=0), (25/S.shape[1],25/S.shape[2]),order=1)
    lo,hi = np.percentile(L,[2,98])
    inds = np.clip((L-lo)/(hi-lo),0,1)*(len(chars)-1)
    print("\nGROUP",j+1,"RGB sum",np.round(D.sum(axis=(1,2)),3),
          "center RGB", np.round(S[:,35:60,34:59].mean(axis=(1,2))*1000,3))
    print("\n".join("".join(chars[r.astype(int)]) for r in inds))
