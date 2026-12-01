# WHY: Prepare EXECUTE batches and record the fixed candidate's hash; this does not run either network.
import numpy as np, hashlib
x=np.load("/work/fewshot_x.npy")
for i,start in enumerate(range(0,len(x),8)):
    path=f"/work/eval_batch_{i}.npy"
    np.save(path,x[start:start+8])
    print(path, "indices",list(range(start,min(start+8,len(x)))))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/fixed_candidate.sha256","w").write(digest+"\n")
print("Fixed candidate SHA256",digest)
