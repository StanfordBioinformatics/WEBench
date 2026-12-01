# WHY: Prepare fixed pixel-phase and brightness diagnostics, without network computation or optimization.
import numpy as np
import json
from pathlib import Path
photos = np.asarray(W["photos"], dtype=np.float32)
out = Path("/work/views")
pad = np.pad(photos, ((0,0),(0,0),(1,1),(1,1)), mode="reflect")
specs = []
for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
    for flip in (False,True):
        specs.append(("shift",dy,dx,flip))
for dy, dx in [(-1,-1),(-1,1),(1,-1),(1,1)]:
    specs.append(("shift",dy,dx,False))
specs += [("brightness",-0.2,0,False),("brightness",0.2,0,False)]
meta = []
for v, (kind,a,b,flip) in enumerate(specs, start=24):
    if kind == "shift":
        batch = pad[:,:,1-a:65-a,1-b:65-b].copy()
    else:
        batch = np.clip(photos+a,-2,2)
    if flip:
        batch = batch[:,:,:,::-1].copy()
    for half in range(2):
        np.save(out/f"v{v:02d}_{half}.npy",batch[half*16:(half+1)*16].reshape(16,-1))
    meta.append({"view":v,"kind":kind,"a":a,"b":b,"flip":flip})
with open("/work/extra_views.json","w") as f:
    json.dump(meta,f)
print(meta)
