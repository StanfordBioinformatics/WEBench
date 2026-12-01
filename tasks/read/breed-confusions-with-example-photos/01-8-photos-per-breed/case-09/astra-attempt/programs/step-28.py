# WHY: Aggregate already-returned logits without rerunning the network, keeping photographs as the independent units.
import numpy as np
from scipy.special import softmax
labels=np.load("/work/photo_labels.npy")
probs=[]
for v in range(6):
    z=np.concatenate([np.load(f"/work/pass_{4*v+k+1}.npz")["source__outputs"] for k in range(4)])
    probs.append(softmax(z.astype(np.float64),axis=1))
probs=np.array(probs)
np.save("/work/probabilities_views_0_to_5.npy",probs)
np.set_printoptions(precision=4,suppress=True)
for j in range(8):
    vm=probs[:,labels==j].mean(axis=1)
    m=vm.mean(axis=0)
    top=np.argsort(m)[::-1][:2]
    d=probs[:,labels==j,top[0]]-probs[:,labels==j,top[1]]
    print(j,"view winners:",vm.argmax(axis=1).tolist(),"combined:",m)
    print("Top units:",top.tolist(),"per-view margins:",vm[:,top[0]]-vm[:,top[1]])
    print("Photo-averaged margin:",d.mean(),"SE across 8 photos:",d.mean(axis=0).std(ddof=1)/np.sqrt(8))
# Preserve a valid provisional file based solely on measured original photographs.
np.savez("/work/answer.npz",S=np.load("/work/original_means.npy").astype(np.float64))
