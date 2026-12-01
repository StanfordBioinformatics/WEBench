# WHY: Measure weight-space colour/spatial structure and downstream coupling; no inputs or activations are computed.
import numpy as np
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
v=S["conv2_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
lum=w.sum(axis=1)
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
dc=w.sum((2,3))
gx=(lum*xx).sum((1,2))
gy=(lum*yy).sum((1,2))
gxx=(lum*xx**2).sum((1,2))
gyy=(lum*yy**2).sum((1,2))
gxy=(lum*xx*yy).sum((1,2))
couple=np.sqrt((v*v).sum((0,2,3)))
print("Columns: index, norm, lum_norm, chroma_DC_norm, lum_DC, gx, gy, gxx, gyy, gxy, conv2_column_norm")
for i in range(32):
    print(i,np.round([np.linalg.norm(w[i]),np.linalg.norm(lum[i])/np.sqrt(3),
                     np.linalg.norm(dc[i]-dc[i].mean()), dc[i].sum(),gx[i],gy[i],
                     gxx[i],gyy[i],gxy[i],couple[i]],3))
print("Luminance filters, 8 onwards:")
print(lum[8:])
print("conv2 spatial energy",np.sum(v*v,axis=(0,1)))
print("conv2 channel DC / energy correlation:")
for i in range(32):
    print(i, "coupling",round(couple[i],3),
          "sum",round(v[:,i].sum(),3),
          "DCnorm",round(np.linalg.norm(v[:,i].sum((1,2))),3))
# Weight-only low-frequency colour mode energy.
P=np.eye(3)-np.ones((3,3))/3
wc=np.einsum("ac,ocuv->oauv",P,w)
print("Total luminance spatial energy", np.sum(lum**2)/3)
print("Total chrominance spatial energy", np.sum(wc**2))
print("Chroma DC-energy fraction", np.sum(dc@P* (dc@P))/15/np.sum(wc**2))
