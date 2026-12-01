# WHY: Summarize the completed camera bank and prepare a fixed translation grid for the three ambiguous supplied photographs.
import numpy as np
import json
names=json.load(open("/work/camera_metadata.json"))
ps=[]
np.set_printoptions(precision=4,suppress=True)
for n,name in enumerate(names,32):
    z=np.load(f"/work/pass_{n}.npz")["source__outputs"].astype(np.float64).reshape(2,8,8)
    e=np.exp(z-z.max(axis=-1,keepdims=True))
    q=e/e.sum(axis=-1,keepdims=True)
    ps.append(q)
    print(n,name,"top units:",q.mean(axis=0).argmax(axis=1))
    print("Beagle [0,3]:",q.mean(axis=0)[1,[0,3]],
          "Birman [2,7]:",q.mean(axis=0)[2,[2,7]],
          "Ragdoll [5,6]:",q.mean(axis=0)[6,[5,6]])
camera=np.concatenate(ps,axis=0)
np.save("/work/probabilities_bank2.npy",camera)
print("Camera-bank mean:\n",camera.mean(axis=0))
p=np.load("/work/photos.npy")
rgb=(p+2)/4
print("Photo RGB means:\n",rgb.mean(axis=(-2,-1)))
for j in (1,2,6):
    padded=np.pad(p[j],((0,0),(2,2),(2,2)),mode="reflect")
    views=[]
    for dy in (-2,0,2):
        for dx in (-2,0,2):
            if dx==0 and dy==0:
                continue
            a=padded[:,2+dy:66+dy,2+dx:66+dx]
            views.extend([a,a[:,:,::-1]])
    a=np.stack(views).astype(np.float32)
    assert a.shape==(16,3,64,64)
    np.save(f"/work/phase_breed_{j}.npy",a)
