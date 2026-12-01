# WHY: Aggregate measured outputs and quantify uncertainty at the original-photograph level; no fitting.
import numpy as np
from scipy.special import softmax
four = np.load("/work/four_view_probs.npy")
shift = []
for v in range(8):
    logits = np.concatenate([np.load(f"/work/pass_{17+4*v+k}.npz")["source__outputs"] for k in range(4)])
    shift.append(softmax(logits.astype(np.float64),axis=1).reshape(8,8,8))
shift = np.stack(shift)
native = np.concatenate([four[:2],shift],axis=0)
allviews = np.concatenate([four,shift],axis=0)
np.save("/work/native_probs.npy",native)
np.save("/work/all_probs.npy",allviews)
np.set_printoptions(precision=5,suppress=True)
rng = np.random.default_rng(60482)
for name,views in [("Native scale",native),("All fixed views",allviews)]:
    print("\n"+name)
    pp=views.mean(axis=0)
    for j in range(8):
        m=pp[j].mean(axis=0)
        boot=pp[j][rng.integers(0,8,size=(50000,8))].mean(axis=1)
        shares=np.bincount(boot.argmax(axis=1),minlength=8)/len(boot)
        order=np.argsort(-m)
        margin=pp[j,:,order[0]]-pp[j,:,order[1]]
        print(j,"mean",m,"winner shares",shares)
        print("  top pair",order[:2],"margin",margin.mean(),"SE",margin.std(ddof=1)/np.sqrt(8))
print("\nNative-scale per-view leaders:")
print(native.mean(axis=2).argmax(axis=2))
print("\nNative-scale photo averages for breeds 0,2,6:")
for j in [0,2,6]:
    print(j,native[:,j].mean(axis=0))
