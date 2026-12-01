# WHY: Define a complete diagnostic contrast grid in advance, not an optimization or search for desired outputs.
import numpy as np, json
original=open("/work/portrait_design.py").read()
styles=[0,5,2,7]
amps=[5,20,45,75]
images=[];meta=[]
for amp in amps:
    code=original.replace("(11 if shaggy else 5)",str(amp))
    code=code.replace("fur[m,None]*12",f"fur[m,None]*{amp}")
    code=code.replace("fur[m,None]*9",f"fur[m,None]*{amp}")
    ns={}
    exec(code,ns)
    for v in range(4,8):
        for k in styles:
            images.append(ns["render"](k,v))
            meta.append({"style":k,"variant":v,"fur_contrast":amp})
images=np.asarray(images,np.float32)
for b in range(4): np.save(f"/work/contrast_batch{b}.npy",images[b*16:(b+1)*16])
json.dump(meta,open("/work/contrast_meta.json","w"))
print("Saved 64 probes: four styles × four backgrounds × four fixed fur contrasts.")
