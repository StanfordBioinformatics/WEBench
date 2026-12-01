# WHY: Save the selected class-to-training-label mapping and summarize completed EXECUTE passes.
import numpy as np
labels=np.array([11,11,2,2,4,11,6,2,2,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.shape==(12,12)
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
outputs=np.concatenate([
    np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,11)
])
print("Completed probe count:",len(outputs))
print("Winning-label counts:",np.bincount(outputs.argmax(axis=1),minlength=12).tolist())
print("Saved /work/answer.npz")
