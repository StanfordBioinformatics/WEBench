# WHY: Summarize all completed probes and write the selected, previously frozen score matrix without fitting or changing weights.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def read(passes):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in passes])
P0=softmax(read(range(1,9)).reshape(16,8,8),axis=-1).mean(0)
D=softmax(read(range(17,25)).reshape(32,4,8),axis=-1).mean(0)
catpasses=list(range(9,17))+list(range(25,29))
C=softmax(read(catpasses).reshape(48,4,8),axis=-1).mean(0)
M=np.zeros((8,8))
M[[0,1,3,4]]=D
M[[2,5,6,7]]=C
maps=np.load("/work/candidate_maps.npy")
print("Completed passes: 1-28; total synthetic inputs:",28*16)
print("Independent anatomy mean probabilities:\n",M)
for name,T in [("initial portraits",P0),("independent anatomy",M),("equal-family summary",(P0+M)/2)]:
    values=T[np.arange(8)[None,:],maps].sum(1)
    print(name,"top frozen candidates:")
    for i in np.argsort(values)[-4:][::-1]:
        print(int(i),maps[i].tolist(),float(values[i]))
chosen=142
expected=np.array([3,0,7,4,1,6,2,5])
assert np.array_equal(maps[chosen],expected)
S=np.load("/work/candidate_scores.npy")[chosen].copy()
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; row argmax:",S.argmax(axis=1).tolist())
