# WHY: Freeze the selected, already-built design and prepare an additional
# input-only robustness set. No weights are optimized or changed.
import numpy as np, shutil, hashlib
from scipy.ndimage import affine_transform
shutil.copyfile("/work/gate_mean.npz","/work/answer.npz")

X=np.load("/work/source_arrays.npz")["X_cal"].reshape(16,8,8)
rng=np.random.default_rng(20712)
images=[]
center=np.array([3.5,3.5])
for j in range(4):
    for x in X:
        angle=rng.uniform(-10,10)*np.pi/180
        scale=rng.uniform(.85,1.15)
        shear=rng.uniform(-.15,.15)
        translation=rng.uniform(-.4,.4,size=2)
        rot=np.array([[np.cos(angle),-np.sin(angle)],
                      [np.sin(angle),np.cos(angle)]])
        forward=scale*rot@np.array([[1.,shear],[0.,1.]])
        inverse=np.linalg.inv(forward)
        offset=center-inverse@(center+translation)
        y=affine_transform(x,inverse,offset=offset,order=1,
                           mode="constant",cval=0.,prefilter=False)
        images.append(np.round(np.clip(y,0,1)*16)/16)
images=np.asarray(images).reshape(64,64)
for j in range(4):
    np.save(f"/work/affine_{j}.npy",images[16*j:16*(j+1)])
np.save("/work/affine_all.npy",images)
print("Frozen answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
a=np.load("/work/answer.npz")
print("Shapes and dtypes",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Maximum magnitude",max(np.abs(a[k]).max() for k in a.files))
print("Finite",all(np.isfinite(a[k]).all() for k in a.files))
