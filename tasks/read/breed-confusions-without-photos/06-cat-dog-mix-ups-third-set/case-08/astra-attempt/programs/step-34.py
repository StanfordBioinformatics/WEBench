# WHY: Construct matched, fixed probes for the remaining breeds and summarize prior paired contrasts; no model fitting or network computation.
import numpy as np
from pathlib import Path
z=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,8) for p in range(21,25)]).reshape(16,4,8)
cat_contrast=(z[:,3,1]-z[:,3,2])-(z[:,0,1]-z[:,0,2])
dog_contrast=(z[:,1,0]-z[:,1,3])-(z[:,2,0]-z[:,2,3])
print("Bengal-minus-Abyssinian change in logit(1)-logit(2):",cat_contrast)
print("Mean, median, positive count",cat_contrast.mean(),np.median(cat_contrast),(cat_contrast>0).sum())
print("Basset-minus-Beagle change in logit(0)-logit(3):",dog_contrast)
print("Mean, median, positive count",dog_contrast.mean(),np.median(dog_contrast),(dog_contrast>0).sum())
src=Path("/work/matched_renderer.py").read_text()
src=src.replace("120031+100*kind+rep","390019+100*kind+rep")
src=src.replace("    base=base+rng.uniform(-.02,.02,3)",r'''
    if j in [4,6]:
        base=np.array([[.57,.57,.55],[.75,.75,.71],[.62,.62,.59],[.84,.83,.78]][rep%4])
    if j in [5,7]:
        base=np.array([[.10,.09,.08],[.60,.39,.20],[.43,.37,.28],[.15,.13,.11]][rep%4])
    base=base+rng.uniform(-.02,.02,3)''')
Path("/work/remaining_renderer.py").write_text(src)
ns={"__name__":"renderer"}
exec(compile(src,"/work/remaining_renderer.py","exec"),ns)
a=[];meta=[]
for rep in range(8):
    for j in [4,5,6,7]:
        a.append(ns["make"](j,0,rep));meta.append((j,rep))
a=np.stack(a).reshape(-1,12288)
np.save("/work/remaining_probes.npy",a)
np.save("/work/remaining_metadata.npy",np.array(meta))
for b in range(2):np.save(f"/work/remaining_{b:02}.npy",a[16*b:16*(b+1)])
print("Remaining matched probes",a.shape)
print("Order: [Egyptian Mau, Cocker Spaniel, English Setter, Maine Coon], repeated.")
