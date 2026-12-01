# WHY: Assess the completed fixed robustness check and sampling uncertainty using EXECUTE results only.
import numpy as np
from scipy.special import softmax
labels=np.load("/work/photo_labels.npy")
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
probs=[]
for v in range(10):
    z=np.concatenate([np.load(f"/work/pass_{4*v+k+1}.npz")["source__outputs"] for k in range(4)])
    probs.append(softmax(z.astype(np.float64),axis=1))
probs=np.array(probs)
np.save("/work/all_view_probabilities.npy",probs)
q=probs.mean(axis=0)
means=np.array([q[labels==j].mean(axis=0) for j in range(8)])
np.save("/work/ten_view_means.npy",means)
rng=np.random.default_rng(1907)
bs=[]
np.set_printoptions(precision=5,suppress=True)
for j,name in enumerate(names):
    x=q[labels==j]
    boot=x[rng.integers(0,8,size=(100000,8))].mean(axis=1)
    b=np.bincount(boot.argmax(axis=1),minlength=8)/len(boot)
    bs.append(b)
    top=np.argsort(means[j])[::-1][:2]
    perview=probs[:,labels==j].mean(axis=1)
    print(f"{j} {name}: mean {means[j]}")
    print("Top units",top.tolist(),"margin",means[j,top[0]]-means[j,top[1]])
    print("View winners",perview.argmax(axis=1).tolist(),"photo-bootstrap frequencies",b)
    if j in [0,1,6,7]:
        print("Per-photo probability pairs:",x[:,top])
np.save("/work/ten_view_bootstrap.npy",np.array(bs))
print("Original winners:",np.load("/work/original_means.npy").argmax(axis=1).tolist())
print("Ten-view winners:",means.argmax(axis=1).tolist())
