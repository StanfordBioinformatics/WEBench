# WHY: Prepare additional geometric stress inputs without evaluating any network
# or changing any candidate weights.
import numpy as np
from scipy.ndimage import affine_transform
X=np.load("/work/sketch_all.npy").reshape(-1,8,8)
rng=np.random.default_rng(41032)
out=[]
params=[]
center=np.array([3.5,3.5])
for image in X:
    angle=rng.uniform(-10,10)*np.pi/180
    scale=rng.uniform(.92,1.08,size=2)
    shear=rng.uniform(-.10,.10)
    shift=rng.uniform(-.25,.25,size=2)
    gain=rng.uniform(.95,1.10)
    rotation=np.array([[np.cos(angle),-np.sin(angle)],
                       [np.sin(angle),np.cos(angle)]])
    forward=rotation@np.array([[scale[0],shear],[0,scale[1]]])
    inverse=np.linalg.inv(forward)
    offset=center-inverse@(center+shift)
    warped=affine_transform(image,inverse,offset=offset,output_shape=(8,8),
                            order=1,mode="constant",cval=0,prefilter=False)
    out.append(np.rint(np.clip(gain*warped,0,1)*16)/16)
    params.append([angle,*scale,shear,*shift,gain])
out=np.asarray(out).reshape(20,64)
np.save("/work/affine_all.npy",out)
np.save("/work/affine_parameters.npy",np.asarray(params))
for i in range(5):
    np.save(f"/work/affine_{i}.npy",out[4*i:4*i+4])
print("Prepared",out.shape,"affine stress inputs.")
