# WHY: Directly summarize measured outputs by transformation family and photograph.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
groups = {
    "Original only": [1],
    "Original and flip": [1,2],
    "Shift/flip grid": list(range(1,19)),
    "Photometric checks": list(range(39,51)),
    "All full-frame views": list(range(1,19))+list(range(39,51)),
}
for name, ids in groups.items():
    z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in ids])
    p = softmax(z,axis=-1)
    per_photo = p.mean(0)
    mean = per_photo.reshape(8,2,8).mean(1)
    print("\n"+name, "\n", mean, "\nLeading units:", mean.argmax(1))
    if name == "All full-frame views":
        np.save("/work/full_frame_means.npy", mean)
        np.save("/work/full_frame_per_photo.npy", per_photo)
        print("Per-photograph means:\n", per_photo)
        order = np.argsort(mean,axis=1)[:,::-1]
        print("Top-two probability gaps:",
              mean[np.arange(8),order[:,0]]-mean[np.arange(8),order[:,1]])
