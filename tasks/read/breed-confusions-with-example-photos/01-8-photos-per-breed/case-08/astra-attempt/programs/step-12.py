# WHY: Summarize flip sensitivity and prepare a fixed augmentation diagnostic for the three uncertain breeds.
import numpy as np
from scipy.special import softmax
labels = np.load("/work/photo_breed.npy")
orig = np.load("/work/original_probabilities.npy")
flip_logits = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(5,9)])
flip = softmax(flip_logits, axis=1)
np.save("/work/flipped_probabilities.npy", flip)
np.set_printoptions(precision=4, suppress=True)
for name, p in [("flipped",flip),("original/flip mean",(orig+flip)/2)]:
    means=np.array([p[labels==j].mean(0) for j in range(8)])
    print(name, "\n",means,"\nwinners", means.argmax(1))
photos=np.asarray(W["photos"])
selected=np.flatnonzero(np.isin(labels,[2,3,5]))
views=[]; indices=[]; transforms=[]
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    padded=np.pad(photos[selected],((0,0),(0,0),(4,4),(4,4)),mode="edge")
    shifted=padded[:,:,4-dy:68-dy,4-dx:68-dx]
    for flip_flag in [False,True]:
        v=shifted[:,:,:,::-1] if flip_flag else shifted
        views.append(v.copy())
        indices.extend(selected.tolist())
        transforms.extend([(dy,dx,int(flip_flag))]*len(selected))
views=np.concatenate(views)
np.savez("/work/shift_metadata.npz",photo_index=indices,transform=transforms)
for b in range(len(views)//16):
    np.save(f"/work/shift_{b:02d}.npy",views[16*b:16*(b+1)])
print("Prepared",len(views),"views in",len(views)//16,"batches.")
