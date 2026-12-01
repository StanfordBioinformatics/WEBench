# WHY: Compare polynomial moments of source and analytically compressed weight tensors.
import numpy as np
g=np.load("/work/compression_geometry.npz")
a=g["a"]; vn=g["vn"]; vg=np.load("/work/gram_colour_weights.npy")
ps=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
pt=ps[g["inside"]]
Bs=np.column_stack([np.ones(15),ps[:,1],ps[:,0],ps[:,1]**2,ps[:,0]*ps[:,1],ps[:,0]**2])
Bt=np.column_stack([np.ones(9),pt[:,1],pt[:,0],pt[:,1]**2,pt[:,0]*pt[:,1],pt[:,0]**2])
ms=a@Bs; mn=vn@Bt; mg=vg@Bt
print("filter: source luminance (x,y,xx,xy,yy); norm-preserved; Gram-preserved")
for i in range(32):
    print(i,np.round(ms[i,0,1:],3),np.round(mn[i,0,1:],3),np.round(mg[i,0,1:],3))
