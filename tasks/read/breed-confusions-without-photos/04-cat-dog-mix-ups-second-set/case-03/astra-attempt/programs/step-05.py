# WHY: Repair a geometric primitive and generate the already specified fixed probes.
import numpy as np
from pathlib import Path
p=Path("/work/render_probes.py")
code=p.read_text().replace(
    "area=np.cross(p[1]-p[0],p[2]-p[0])",
    "area=(p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[1,1]-p[0,1])*(p[2,0]-p[0,0])")
p.write_text(code)
ns={}; exec(code,ns)
images=[]; labels=[]; families=[]; seeds=[]
for family,count in [(0,32),(1,16),(2,16)]:
    for seed in range(count):
        for j in range(8):
            images.append(ns["render"](j,seed,family))
            labels.append(j); families.append(family); seeds.append(seed)
images=np.stack(images)
for b in range(len(images)//16):
    np.save(f"/work/probes_{b:02d}.npy",images[16*b:16*b+16].reshape(16,-1))
np.savez("/work/probe_manifest.npz",labels=labels,families=families,seeds=seeds)
print("Created",len(images),"fixed probes in 32 batches.")
print("Input range:",images.min(),images.max())
print("Family 0: batches 00–15; family 1: 16–23; family 2: 24–31.")
