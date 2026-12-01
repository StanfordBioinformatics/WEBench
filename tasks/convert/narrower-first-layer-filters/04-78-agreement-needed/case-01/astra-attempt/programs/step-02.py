# WHY: Measure only weight-domain colour, frequency, and downstream-coupling structure.
import numpy as np
z = np.load("/work/source_weights.npz")
w, b, v = z["conv1_w"], z["conv1_b"], z["conv2_w"]
rgb = np.array([[1,1,1],[1,0,-1],[1,-2,1]], dtype=float)
rgb /= np.linalg.norm(rgb,axis=1,keepdims=True)
wc = np.einsum("ac,ocuv->oauv",rgb,w)
lum_frac = np.sum(wc[:,0]**2,axis=(1,2))/np.sum(w*w,axis=(1,2,3))
dc = w.sum(axis=(2,3))
coupling = np.sqrt(np.sum(v*v,axis=(0,2,3)))
print("filter | luminance energy fraction | RGB DC | conv2 coupling | outer fraction")
for i in range(32):
    print(i, round(float(lum_frac[i]),3), np.round(dc[i],3),
          round(float(coupling[i]),3),
          round(float(np.sum(w[i,:,:,[0,4]]**2)/np.sum(w[i]**2)),3))
print("aggregate colour energy:",np.sum(wc*wc,axis=(0,2,3)))
print("colour-normalized horizontal neighbouring coefficient correlations:")
for c in range(3):
    x=wc[:,c]
    xn=x/(np.linalg.norm(x.reshape(32,-1),axis=1)[:,None,None]+1e-20)
    for lag in range(1,5):
        print(c, lag, round(float(np.sum(xn[:,:,:-lag]*xn[:,:,lag:])/np.sqrt(
            np.sum(xn[:,:,:-lag]**2)*np.sum(xn[:,:,lag:]**2))),4))
print("conv2 biases:",np.round(z["conv2_b"],3))
