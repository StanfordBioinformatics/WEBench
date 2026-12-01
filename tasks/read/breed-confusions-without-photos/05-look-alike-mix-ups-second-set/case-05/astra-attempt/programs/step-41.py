# WHY: Extend an already-defined crop uniformly to consecutive prebuilt batches, with no output-based selection.
import numpy as np
from scipy.ndimage import zoom
from scipy.special import softmax
for b in range(4,10):
    A=np.load(f"/work/portraits_{b:02d}.npy")
    out=[]
    for x in A:
        im=x.transpose(1,2,0)*.25+.5
        im=zoom(im[7:51,10:54],(64/44,64/44,1),order=1)
        out.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32))
    np.save(f"/work/crop_extension_{b-4:02d}.npy",np.stack(out))
for title,start in [("head crop",17),("texture",21),("crop + texture",25)]:
    L=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(start,start+4)])
    L=L.reshape(4,8,2,8).transpose(1,0,2,3).reshape(8,8,8)
    print(title)
    print(np.round(softmax(L,axis=-1).mean(1),3))
    print("0-minus-3 logits by breed:",np.round((L[:,:,0]-L[:,:,3]).mean(1),3))
    print("1-minus-7 logits by breed:",np.round((L[:,:,1]-L[:,:,7]).mean(1),3))
print("Created six additional batches using the unchanged crop.")
