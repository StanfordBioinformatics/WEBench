# WHY: Analyze only saved EXECUTE outputs and confirm the submitted file is unchanged.
import numpy as np
import hashlib
from pathlib import Path
max_abs=0.0
max_norm=0.0
count=0
per_output=np.zeros(4)
for i in range(1,7):
    P=np.load(f"/work/pass_{i}.npz")
    source=P["source__outputs"]
    candidate=P["answer__outputs"]
    error=abs(candidate-source)
    normalized=error/np.maximum(1,abs(source))
    assert np.all(normalized<=1e-5)
    max_abs=max(max_abs,float(np.max(error)))
    max_norm=max(max_norm,float(np.max(normalized)))
    per_output=np.maximum(per_output,np.max(error,axis=0))
    count+=len(source)
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
assert digest==Path("/work/candidate_sha256.txt").read_text().strip()
print("EXECUTE passes: 1-6")
print("Point evaluations per network:",count)
print("Maximum absolute error:",max_abs)
print("Maximum normalized error:",max_norm)
print("Maximum absolute error per output:",per_output)
print("All observed gates passed; candidate unchanged.")
