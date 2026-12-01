# WHY: Write the selected predeclared score matrix, summarize completed probes, and verify weight immutability.
import json
import numpy as np
from scipy.special import softmax

S=np.load("/work/hypotheses/map_07.npz")["S"].astype(np.float64)
np.savez("/work/answer.npz",S=S)

original=np.load("/work/source_weights.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert unchanged
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()

pass_blocks={1:0,2:1,3:2,4:3,5:4,6:32,7:33,8:34,9:35,10:5,11:6,12:7}
pass_blocks.update({p:36+(p-13) for p in range(13,21)})
pass_blocks.update({p:8+(p-21) for p in range(21,45)})
O=np.empty((704,8),dtype=np.float64)
for p,b in pass_blocks.items():
    z=np.load(f"/work/pass_{p}.npz")
    O[b*16:(b+1)*16]=z["source__outputs"].reshape(16,8)
with open("/work/pass_blocks.json","w") as f: json.dump(pass_blocks,f)
np.save("/work/probe_outputs.npy",O)

L=O[:512].reshape(64,8,8)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("All original arrays unchanged:",unchanged)
print("Measured: 44 passes, 704 synthetic inputs; no natural photographs.")
print("Mean softmax probabilities on the 64 prebuilt variants per proxy breed:")
print(softmax(L,axis=2).mean(axis=0))
print("Paired proxy contrasts: positive favors unchanged orientation, negative favors swap.")
for a,b in [(0,1),(3,4),(2,7),(5,6)]:
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print((a,b),"mean",round(float(d.mean()),4),
          "first/second half",np.round([d[:32].mean(),d[32:].mean()],4),
          "portrait/wide",np.round([d[np.arange(64)%3!=2].mean(),
                                   d[np.arange(64)%3==2].mean()],4))
print("Submitted row argmax:",S.argmax(axis=1).tolist())
print("S:")
print(S)
