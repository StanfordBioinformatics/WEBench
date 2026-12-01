# WHY: Summarize saved EXECUTE results only; no networks are run or weights changed.
import numpy as np
import hashlib

absolute = []
normalized = []
count = 0
for p in range(1,6):
    R = np.load(f"/work/pass_{p}.npz")
    source = R["source__outputs"]
    target = R["answer__outputs"]
    err = np.abs(target-source)
    rel = err/np.maximum(1.0,np.abs(source))
    absolute.append(err.ravel())
    normalized.append(rel.ravel())
    count += len(source)
    print(f"Pass {p}: max absolute={err.max():.12g}, "
          f"max normalized={rel.max():.12g}, all pass={bool(np.all(rel<=1e-5))}")
print("Total points:",count)
print("Overall maximum absolute error:",np.max(np.concatenate(absolute)))
print("Overall maximum normalized error:",np.max(np.concatenate(normalized)))
print("answer.npz SHA256:",
      hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
