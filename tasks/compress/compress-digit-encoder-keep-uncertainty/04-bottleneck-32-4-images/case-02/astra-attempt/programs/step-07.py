# WHY: Prepare a fixed diagnostic input suite without evaluating a network.
# Candidate files remain unchanged. Inputs use only supplied images, supplied
# summary statistics, and the previously constructed weight-Gram covariance.
import numpy as np
from scipy.ndimage import affine_transform
from scipy.linalg import eigh
import json
X=np.load('/work/calibration.npy')
Q=np.load('/work/design_metrics.npz')
center=np.array([3.5,3.5])
transforms=[
    ('left',np.eye(2),np.array([0.,-.45])),
    ('right',np.eye(2),np.array([0.,.45])),
    ('up',np.eye(2),np.array([-.45,0.])),
    ('down',np.eye(2),np.array([.45,0.])),
    ('rotate_minus',np.array([[np.cos(-.16),-np.sin(-.16)],[np.sin(-.16),np.cos(-.16)]]),np.zeros(2)),
    ('rotate_plus',np.array([[np.cos(.16),-np.sin(.16)],[np.sin(.16),np.cos(.16)]]),np.zeros(2)),
    ('shear_minus',np.array([[1.,0.],[-.16,1.]]),np.zeros(2)),
    ('shear_plus',np.array([[1.,0.],[.16,1.]]),np.zeros(2)),
]
images=[]; labels=[]
for name,A,t in transforms:
    inv=np.linalg.inv(A)
    offset=center-inv@(center+t)
    for i,x in enumerate(X):
        y=affine_transform(x.reshape(8,8),inv,offset=offset,
                           output_shape=(8,8),order=1,mode='constant',cval=0.,prefilter=False)
        images.append(np.round(np.clip(y,0,1).reshape(64)*16)/16)
        labels.append(f'{name}_cal{i}')
rng=np.random.default_rng(62139)
ev,vec=eigh(Q['Cw'])
root=vec*np.sqrt(np.maximum(ev,0))
mean=.75*Q['mw']+.25*Q['mc']
for i in range(32):
    # Gaussian moment probes are not decoder executions or claimed digit data.
    y=mean+root@rng.standard_normal(64)
    images.append(np.round(np.clip(y,0,1)*16)/16)
    labels.append(f'moment_probe_{i}')
images=np.array(images,dtype=np.float64)
np.save('/work/diagnostic_inputs.npy',images)
for j in range(16):
    np.save(f'/work/diagnostic_{j:02d}.npy',images[j*4:j*4+4])
json.dump(labels,open('/work/diagnostic_labels.json','w'))
print("Prepared",images.shape,"in 16 batches; 32 perturbed calibration images and 32 synthetic moment probes.")
