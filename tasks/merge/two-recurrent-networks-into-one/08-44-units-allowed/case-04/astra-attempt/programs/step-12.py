# WHY: Prepare independent validation batches and record the fixed candidate hash; no weight changes or network execution.
import numpy as np, hashlib, json
from pathlib import Path
X=np.load("/work/test_inputs.npy")
for i in range(12):
    np.save(f"/work/validation_{i+1:02d}.npy",X[5+5*i:10+5*i])
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/fixed_candidate.json").write_text(json.dumps({"sha256":digest,"validation_sequences":60}))
print("Fixed candidate SHA256:",digest)
print("Prepared validation_01.npy through validation_12.npy, five sequences each.")
