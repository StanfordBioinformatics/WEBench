# WHY: Analyze spatial patterns and moments of the weights to guide an analytic kernel conversion.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
basis = np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
basis /= np.linalg.norm(basis,axis=1,keepdims=True)
v = np.einsum("kc,ocuv->okuv",basis,w)
yy,xx = np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
for o in range(32):
    print("\nFILTER",o,"basis energies",np.round(np.sum(v[o]**2,axis=(1,2)),3))
    print("luminance:\n",np.round(v[o,0],3))
    if np.sum(v[o,1:]**2)>np.sum(v[o,0]**2):
        k = 1 + np.argmax(np.sum(v[o,1:]**2,axis=(1,2)))
        print("dominant colour component",k,":\n",np.round(v[o,k],3))
    print("luminance DC, x, y, xx, xy, yy:",
          np.round([np.sum(v[o,0]*p) for p in [np.ones_like(xx),xx,yy,xx**2,xx*yy,yy**2]],3))
print("\nconv2 input-channel norms:")
print(np.round(np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3))),3))
print("conv1 singular values:",np.round(np.linalg.svd(w.reshape(32,-1),compute_uv=False),3))
