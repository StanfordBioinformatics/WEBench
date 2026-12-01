# WHY: Directly summarize saved EXECUTE outputs by predetermined view family; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=145)

groups = {
    "original_and_flip": [2],
    "translations": list(range(26,34)),
    "photometric": list(range(34,42)),
    "rotations": list(range(47,51)),
    "blur": list(range(42,45)),
    "sharpen": list(range(45,47)),
    "crop56": list(range(3,12)),
    "crop48": list(range(12,21)),
    "crop40": list(range(21,26)),
}
summaries={}
for name,passes in groups.items():
    Z=np.stack([np.load(f"/work/pass_{k}.npz")["source__outputs"].reshape(2,8,8) for k in passes])
    P=softmax(Z,axis=-1)
    mean=P.mean(axis=(0,1))
    summaries[name]=mean
    order=np.argsort(-mean,axis=1)[:,:3]
    print("\n",name)
    for j in range(8):
        print(j, [(int(u),round(float(mean[j,u]),3)) for u in order[j]])
    print("Chihuahua mean probabilities at units 1,7:",mean[1,[1,7]])
    print("Yorkshire mean probabilities at units 1,7:",mean[7,[1,7]])
    print("Yorkshire mean logit(1)-logit(7):",float((Z[:,:,7,1]-Z[:,:,7,7]).mean()))

base=[2]+list(range(26,34))+list(range(47,51))
P=np.stack([softmax(np.load(f"/work/pass_{k}.npz")["source__outputs"],axis=-1).reshape(2,8,8) for k in base])
print("\nFull-frame geometric panel, mean probabilities:\n",P.mean(axis=(0,1)))
np.savez("/work/evidence_summary.npz", **summaries, full_frame_geometry=P.mean(axis=(0,1)))
