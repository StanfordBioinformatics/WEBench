# WHY: Split the already-generated independent inputs into EXECUTE-sized validation batches; leave the candidate unchanged.
import numpy as np, hashlib
x=np.load("/work/test_inputs.npy")
for k in range(1,8):
    np.save(f"/work/test_batch_{k}.npy",x[5*k:5*k+5])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/candidate_sha256.txt","w").write(digest+"\n")
print("Prepared seven batches of five sequences.")
print("Unchanged candidate SHA256:",digest)
