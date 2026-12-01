# WHY: Build a fixed synthetic probe suite for EXECUTE, without running any network.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
from itertools import product
rng=np.random.default_rng(164731)
probes=[]
names=[]
for z in np.linspace(-2,2,8):
    probes.append(np.full((3,64,64),z))
    names.append(f"gray {z:.3f}")
for rgb in product([-1.5,1.5],repeat=3):
    probes.append(np.broadcast_to(np.array(rgb)[:,None,None],(3,64,64)).copy())
    names.append(f"solid {rgb}")
for scale in [2,4,8,16]:
    for i in range(4):
        z=rng.normal(size=(3,scale,scale))
        z=zoom(z,(1,64/scale,64/scale),order=1)
        z=z/(z.std()+1e-9)
        mu=rng.uniform(-.6,.6,size=(3,1,1))
        probes.append(np.clip(.9*z+mu,-2,2))
        names.append(f"color field {scale} {i}")
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
for i in range(16):
    bg=rng.uniform(-1.3,1.3,size=(3,1,1))
    fg=rng.uniform(-1.8,1.8,size=(3,1,1))
    angle=rng.uniform(0,2*np.pi)
    a=xx*np.cos(angle)+yy*np.sin(angle)
    b=-xx*np.sin(angle)+yy*np.cos(angle)
    mask=np.exp(-((a/.55)**2+(b/.75)**2)*2)[None,:,:]
    texture=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,1.2,1.2))
    texture=texture/(texture.std()+1e-9)
    probes.append(np.clip(bg+(fg-bg)*mask+.3*texture,-2,2))
    names.append(f"colored oval {i}")
for i in range(16):
    scale=[1,2,4,8][i//4]
    z=gaussian_filter(rng.normal(size=(64,64)),sigma=scale)
    z=z/(z.std()+1e-9)
    tint=rng.uniform(-.4,.4,size=(3,1,1))
    probes.append(np.clip(np.broadcast_to(z,(3,64,64))+tint,-2,2))
    names.append(f"achromatic texture {scale} {i%4}")
a=np.array(probes,dtype=np.float64)
for k in range(4):
    np.save(f"/work/probes{k}.npy",a[16*k:16*(k+1)])
np.save("/work/probe_names.npy",np.array(names))
print("Built",a.shape,"range",a.min(),a.max())
# Enumerate the task's complete fixed candidate set, without scoring behavior.
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
candidates=[]
for choices in product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1):
        continue
    labels=np.arange(12)
    for g,t in zip(groups,choices):
        if t!=-1:
            labels[g]=t
    candidates.append(np.eye(12)[labels])
np.save("/work/fixed_candidates.npy",np.array(candidates))
print("Enumerated",len(candidates),"allowed mappings.")
