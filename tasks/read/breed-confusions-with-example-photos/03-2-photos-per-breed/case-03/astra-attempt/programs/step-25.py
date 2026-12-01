# WHY: Prepare a complete fixed sub-stride translation grid, with both orientations; no network computation.
import numpy as np, json
x = np.load("/work/supplied_photos.npy")
padded = np.pad(x, ((0,0),(0,0),(2,2),(2,2)), mode="edge")
meta = []
for dy in [-1,0,1,2]:
    for dx in [-1,0,1,2]:
        if dy == dx == 0:
            continue
        a = padded[:,:,2+dy:66+dy,2+dx:66+dx]
        for flip in [False, True]:
            path = f"/work/phase_{len(meta)+1:02d}.npy"
            b = a[:,:,:,::-1] if flip else a
            np.save(path, np.ascontiguousarray(b, dtype=np.float32))
            meta.append(dict(path=path, dy=dy, dx=dx, flip=flip))
with open("/work/phases.json","w") as f:
    json.dump(meta,f,indent=2)
print("Prepared", len(meta), "fixed views.")
print([(i+1,m["dy"],m["dx"],m["flip"]) for i,m in enumerate(meta)])
