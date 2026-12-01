# WHY: Predefine candidate maps and synthetic probes from breed-independent color/texture designs.
# No network is evaluated here, and no probe is optimized against network behavior.
import numpy as np, itertools, json
from pathlib import Path
p=Path("/work/candidates"); p.mkdir(exist_ok=True)
pairs=[(0,5),(1,3),(2,7),(4,6)]
maps=[]
for bits in itertools.product([0,1],repeat=4):
    m=np.arange(8)
    for bit,(a,b) in zip(bits,pairs):
        if bit: m[a],m[b]=b,a
    name="".join(map(str,bits))
    np.savez(p/f"map_{name}.npz",S=np.eye(8,dtype=np.float64)[m])
    maps.append({"name":name,"map":m.tolist()})
json.dump(maps,open("/work/candidate_maps.json","w"))

Y,X=np.mgrid[:64,:64]
rng=np.random.default_rng(418)
colors=np.array([
    [190,120,65], [150,110,75], [210,170,110], [225,205,165],
    [150,150,150], [95,100,110], [205,205,205], [55,55,55]
],float)
labels=["ruddy","brown","gold","cream","gray","slate","white","dark"]
images=[]; meta=[]
for typ in ["plain","fine_noise","spots","stripes","black_white","long_fur"]:
    for name,c in zip(labels,colors):
        noise=rng.normal(size=(64,64))
        if typ=="plain":
            im=np.broadcast_to(c,(64,64,3)).copy()
        elif typ=="fine_noise":
            im=c+noise[:,:,None]*30
        elif typ=="spots":
            mask=np.zeros((64,64),bool)
            for _ in range(85):
                cy,cx=rng.uniform(0,64,2); r=rng.uniform(1,2.7)
                mask|=(X-cx)**2+(Y-cy)**2<r*r
            im=np.broadcast_to(c,(64,64,3)).copy()
            im[mask]*=0.28
            im+=noise[:,:,None]*7
        elif typ=="stripes":
            mask=np.sin(X*.85+1.1*np.sin(Y*.18))>.45
            im=np.broadcast_to(c,(64,64,3)).copy()
            im[mask]*=.30
            im+=noise[:,:,None]*7
        elif typ=="black_white":
            mask=(np.sin(X*.14)+np.cos(Y*.18)+np.sin((X+Y)*.1))>0
            im=np.broadcast_to(c,(64,64,3)).copy()
            im[mask]*=.12
            im+=noise[:,:,None]*5
        else:
            from scipy.ndimage import gaussian_filter
            tex=gaussian_filter(noise,(3.0,.45))
            tex=tex/tex.std()
            im=c+tex[:,:,None]*35
        im=np.clip(im,0,255)
        images.append((im.transpose(2,0,1)/255-.5)/.25)
        meta.append(typ+":"+name)
np.save("/work/texture_probes.npy",np.asarray(images,dtype=np.float32))
json.dump(meta,open("/work/texture_probe_names.json","w"))
for b in range(3):
    np.save(f"/work/texture_batch{b}.npy",np.asarray(images[b*16:(b+1)*16],dtype=np.float32))
print("Saved 16 fixed paired-cycle alternatives and 48 fixed texture probes.")
print(list(enumerate(meta)))
