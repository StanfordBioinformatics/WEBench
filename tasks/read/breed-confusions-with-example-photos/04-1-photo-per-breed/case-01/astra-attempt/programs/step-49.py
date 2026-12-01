# WHY: Summarize EXECUTE results without fitting, inspect image color statistics,
# and prepare four fixed photometric diagnostic batches.
import numpy as np
from scipy.special import softmax
from pathlib import Path
import json

groups = {
    "original_and_flip": [2],
    "original_plus_4px_shifts": list(range(2,11)),
    "8px_shifts": list(range(11,19)),
    "crop56": list(range(19,24)),
    "crop48": list(range(24,29)),
    "crop40": list(range(29,34)),
    "crop32": list(range(34,39)),
    "mild_photometric": list(range(39,45)),
    "zoom_out": [45,46],
}
summaries = {}
for name, passes in groups.items():
    p = np.concatenate([
        softmax(np.load(f"/work/pass_{n}.npz")["source__outputs"],axis=-1).reshape(2,8,8)
        for n in passes],axis=0)
    mean = p.mean(axis=0)
    summaries[name] = mean.tolist()
    print("\n"+name)
    for j in range(8):
        top = np.argsort(-mean[j])[:3]
        print(j, " ".join(f"{u}:{mean[j,u]:.3f}" for u in top))
Path("/work/group_summaries.json").write_text(json.dumps(summaries,indent=2))

x = np.load("/work/original_photos.npy")
pixels = x/4 + 0.5
print("\nMean RGB [0,1]:\n", np.round(pixels.mean(axis=(2,3)),3))
for j in (2,3):
    print("Breed",j,"top-left 32x32 channel mean/std:",
          np.round(pixels[j,:,:32,:32].mean(axis=(1,2)),3),
          np.round(pixels[j,:,:32,:32].std(axis=(1,2)),3))
    gray = (pixels[j]*np.array([.299,.587,.114])[:,None,None]).sum(axis=0)
    small = gray.reshape(16,4,16,4).mean(axis=(1,3))
    chars = np.asarray(list(" .:-=+*#%@"))
    print("\n".join("".join(chars[np.minimum((row*10).astype(int),9)]) for row in small))

gray = (x*np.array([.299,.587,.114],dtype=np.float32)[None,:,None,None]).sum(1,keepdims=True)
gray = np.repeat(gray,3,axis=1)
np.save("/work/probe_gray.npy",
        np.concatenate([gray,gray[:,:,:,::-1]],axis=0).astype(np.float32))

channel_means = pixels.mean(axis=(2,3),keepdims=True)
gains = np.clip(channel_means.mean(axis=1,keepdims=True) /
                np.maximum(channel_means,1e-6), .8,1.25)
wb = (np.clip(pixels*gains,0,1)-.5)*4
np.save("/work/probe_whitebalance.npy",
        np.concatenate([wb,wb[:,:,:,::-1]],axis=0).astype(np.float32))

np.save("/work/probe_exposure.npy",
        np.concatenate([np.clip(x-.5,-2,2),np.clip(x+.5,-2,2)],axis=0).astype(np.float32))
mean = x.mean(axis=(1,2,3),keepdims=True)
np.save("/work/probe_contrast.npy",
        np.concatenate([np.clip(mean+.65*(x-mean),-2,2),
                        np.clip(mean+1.35*(x-mean),-2,2)],axis=0).astype(np.float32))
print("\nPrepared four diagnostic batches; no network was evaluated in this code.")
