# WHY: Create evaluation-only image transformations; this does not evaluate or fit any network.
import numpy as np, json
from scipy.ndimage import affine_transform
A=np.load("/work/source_arrays.npz")
X=A["X_cal"].reshape(-1,8,8)
center=np.array([3.5,3.5])
def warp(image, shift=(0.,0.), scale=1., shear=0.):
    forward=np.array([[scale,0.],[shear,scale]])
    inverse=np.linalg.inv(forward)
    offset=center-inverse@(center+np.array(shift))
    out=affine_transform(image,inverse,offset=offset,output_shape=(8,8),
                         order=1,mode="grid-constant",cval=0.,prefilter=False)
    return np.clip(np.rint(out*16)/16,0,1).ravel()
sets={}
for level,trans,scale,shear in [("mild",.4,.1,.12),("strong",.8,.2,.24)]:
    specs=[
        ("left",dict(shift=(0.,-trans))),("right",dict(shift=(0.,trans))),
        ("up",dict(shift=(-trans,0.))),("down",dict(shift=(trans,0.))),
        ("shrink",dict(scale=1-scale)),("expand",dict(scale=1+scale)),
        ("shear_left",dict(shear=-shear)),("shear_right",dict(shear=shear))]
    rows=[]; labels=[]
    for name,kw in specs:
        for i,image in enumerate(X):
            rows.append(warp(image,**kw)); labels.append([name,i])
    sets[level]=np.asarray(rows,dtype=np.float64)
    np.save(f"/work/{level}.npy",sets[level])
    np.save(f"/work/{level}_0.npy",sets[level][:16])
    np.save(f"/work/{level}_1.npy",sets[level][16:])
    json.dump(labels,open(f"/work/{level}_labels.json","w"))
    print(level,sets[level].shape,"mean squared change",
          np.mean(np.sum((sets[level]-np.tile(X.reshape(4,64),(8,1)))**2,axis=1)))
