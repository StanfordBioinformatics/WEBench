# WHY: Examine spatial weight structure and cross-layer Gram consistency, using only supplied weights.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz")
a=z["W1"]; b=z["b1"]; v=z["W2"]; c=z["W3"]@v
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for j in range(12):
    im=a[j].reshape(28,28)
    sm=im.reshape(7,4,7,4).mean((1,3))
    print("UNIT",j,"bias",b[j],"class direction",c[:,j])
    print(sm)
print("Corner weights (top and bottom 2x2 in each corner):")
inds=np.array([r*28+s for r in [0,1,26,27] for s in [0,1,26,27]])
print(a[:,inds])
print("corner mean + bias:",a[:,inds].mean(1)+b)
for sigma in [0,1,2,3]:
    aa=np.stack([gaussian_filter(r.reshape(28,28),sigma).ravel() for r in a])
    g=aa@aa.T
    g/=np.sqrt(np.outer(np.diag(g),np.diag(g)))
    print("Spatial sigma",sigma,"cosines:\n",g)
    for desc,mat in [("W2",v.T@v),("class",c.T@c)]:
        mat=mat/np.sqrt(np.outer(np.diag(mat),np.diag(mat)))
        print(desc,"offdiag mismatch by unit",np.sum((g-mat)**2,axis=1))
