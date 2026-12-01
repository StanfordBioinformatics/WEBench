# WHY: Correct diagnostic image resampling at boundaries; candidates remain unchanged.
import numpy as np
from scipy.ndimage import affine_transform
X=np.asarray(W["X_cal"])
rng=np.random.default_rng(240518)
images=[]
center=np.array([3.5,3.5])
for x in X:
    theta=rng.uniform(-9,9)*np.pi/180
    scale=rng.uniform(.95,1.05)
    A=np.array([[np.cos(theta),-np.sin(theta)],
                [np.sin(theta), np.cos(theta)]])/scale
    shift=rng.uniform(-.3,.3,size=2)
    offset=center-A@(center+shift)
    y=affine_transform(x.reshape(8,8),A,offset=offset,
                       output_shape=(8,8),order=1,mode="grid-constant",cval=0,
                       prefilter=False)
    images.append(np.round(np.clip(y,0,1)*16).reshape(64)/16)
std=np.sqrt(X.var(axis=0))
for x in X:
    y=x+rng.normal(size=64)*(.2*std)
    images.append(np.round(np.clip(y,0,1)*16)/16)
images=np.asarray(images,dtype=np.float64)
np.save("/work/stress.npy",images)
for j in range(8):
    np.save(f"/work/stress{j}.npy",images[16*j:16*(j+1)])
print("Mean squared displacement:",
      [float(np.mean(np.sum((images[i:i+64]-X)**2,axis=1))) for i in (0,64)])
