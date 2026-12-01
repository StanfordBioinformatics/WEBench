# WHY: Inspect composed filter tensors and head coefficients for the tentative exception group; weights only.
import numpy as np
from scipy.ndimage import zoom
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
K=np.load("/work/effective_filters.npy")
chars=" .:-=+*#%@"
for i in [30,58,74,112,36,39,91,101,115]:
    e=(A[i]@K.reshape(128,-1)).reshape(3,*K.shape[-2:])
    grid=zoom(e.sum(0),(15/e.shape[-2],15/e.shape[-1]),order=1)
    scale=max(np.max(abs(grid)),1e-12)
    inds=np.clip(((grid/scale+1)*4.5).astype(int),0,9)
    print("row",i,"d",round(d[i],3),"RGB sums",np.round(e.sum((1,2)),1),
          "top positive",[(int(j),round(A[i,j],2)) for j in np.argsort(A[i])[-8:][::-1]])
    print("\n".join("".join(chars[j] for j in row) for row in inds))
