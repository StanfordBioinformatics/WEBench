# WHY: Compute descriptive softmax summaries of EXECUTE results, keeping augmentation families and the two photographs distinct.
import numpy as np
from scipy.special import softmax
z=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,51)])
p=softmax(z.astype(np.float64),axis=-1)
np.save("/work/measured_probabilities.npy",p)
groups={
    "original_and_flip":[1,2],
    "translations":list(range(3,19)),
    "central_crops":list(range(19,27)),
    "corner_crops":list(range(27,35)),
    "photometric":list(range(35,43))+list(range(47,51)),
    "rotations":list(range(43,47)),
    "full_frame_noninterpolated":list(range(1,19))+list(range(35,43))+list(range(47,51)),
    "all_views":list(range(1,51))
}
np.set_printoptions(precision=4,suppress=True)
for name,ids in groups.items():
    a=p[np.array(ids)-1]
    bybreed=a.reshape(len(ids),8,2,8).mean(axis=(0,2))
    print("\n"+name)
    print(bybreed)
    print("row maxima:",bybreed.argmax(axis=1).tolist())
ids=np.array(groups["full_frame_noninterpolated"])-1
print("\nFull-frame mean per photograph:")
print(p[ids].mean(axis=0))
print("\nAll-view mean per photograph:")
print(p.mean(axis=0))
print("\nUnit 1 minus unit 7, full-frame mean softmax differences per photograph:")
print((p[ids,:,1]-p[ids,:,7]).mean(axis=0))
