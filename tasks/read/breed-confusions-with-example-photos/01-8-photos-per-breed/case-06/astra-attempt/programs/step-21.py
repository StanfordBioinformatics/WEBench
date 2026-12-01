# WHY: Prepare a fixed translation/reflection sensitivity check; all network evaluations remain in EXECUTE.
import numpy as np, json
photos = np.asarray(W["photos"], dtype=np.float32)
specs = [(-4,0),(4,0),(0,-4),(0,4)]
manifest = []
for flip in [False, True]:
    for dy,dx in specs:
        x = photos[:, :, :, ::-1] if flip else photos
        padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
        shifted = padded[:, :, 4-dy:68-dy, 4-dx:68-dx]
        v = len(manifest)
        for k in range(4):
            np.save(f"/work/shift_{v}_{k}.npy",
                    np.ascontiguousarray(shifted[16*k:16*k+16]).reshape(16,-1))
        manifest.append({"view":v,"flip":flip,"dy":dy,"dx":dx})
with open("/work/shift_manifest.json","w") as f:
    json.dump(manifest,f)
print(manifest)
