# WHY: Prepare fixed robustness checks and freeze the submitted candidate's hash.
import numpy as np
import hashlib
from pathlib import Path
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
flip=x[:,:,:,::-1].copy()
pad=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="edge")
diagonal=pad[:,:,8:72,8:72].copy()
tests=np.concatenate([flip,diagonal])
for i in range(9):
    np.save(f"/work/robust_{i:02d}.npy",tests[8*i:8*(i+1)])
np.save("/work/robust_example_index.npy",np.tile(np.arange(36),2))
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/frozen_hash.txt").write_text(digest)
print("Frozen answer SHA256:",digest)
print("Robustness inputs:",len(tests))
