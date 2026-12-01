# WHY: Summarize the completed measurements by fixed transformation family and retain per-photo variation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=5, suppress=True)
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,51)])
P=softmax(L.astype(np.float64),axis=-1)
np.save("/work/all_measured_probabilities.npy",P)
families={
    "original":[0],
    "original_and_flip":[0,13],
    "all_flip_shifts":list(range(18)),
    "crop56":list(range(18,28)),
    "crop48":list(range(28,38)),
    "photometric":list(range(38,50)),
    "no_crops":list(range(18))+list(range(38,50)),
    "all_views":list(range(50)),
}
summaries={}
for name,idx in families.items():
    M=P[idx].mean(axis=0).reshape(8,2,8).mean(axis=1)
    summaries[name]=M
    print("\n"+name, "top units:",M.argmax(axis=1))
    print(M)
print("\nNo-crop means per photo:")
print(P[families["no_crops"]].mean(axis=0))
print("\nAll-view means per photo:")
print(P.mean(axis=0))
np.savez("/work/evidence_summary.npz",**summaries)

x=np.load("/work/supplied_photos.npy").astype(np.float64)
rgb=(x/4+0.5)*255
print("\nRaw supplied-photo RGB means (whole photo | central 32x32), not network activations:")
for i in range(16):
    print(i, np.round(rgb[i].mean(axis=(1,2)),1),
          np.round(rgb[i,:,16:48,16:48].mean(axis=(1,2)),1))
