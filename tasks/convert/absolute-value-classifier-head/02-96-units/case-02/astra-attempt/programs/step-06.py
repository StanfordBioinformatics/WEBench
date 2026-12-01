# WHY: Analyze EXECUTE-returned results only, and prepare additional supplied-input batches.
import numpy as np, hashlib
P=np.load("/work/pass_1.npz")
print("pass keys",P.files)
ys=P["source__outputs"]; yt=P["answer__outputs"]
err=np.sqrt(np.mean((yt-ys)**2,axis=1))
print("per-vector RMS logit errors",err)
print("relative RMS",np.sqrt(np.mean(err**2))/2.46139150146327)
print("max relative error",np.max(err)/2.46139150146327)
print("class agreement",np.mean(ys.argmax(axis=1)==yt.argmax(axis=1)))
D=np.load("/work/design_record.npz")
hs=P["source__hidden"]
print("folded-unit observed ranges")
for i in D["fold"]:
    print(int(i),float(hs[:,i].min()),float(hs[:,i].max()))
X=np.array(W["calibration"])
rng=np.random.default_rng(126011)
indices=rng.permutation(np.arange(8,512))[:392]
for batch in range(49):
    np.save(f"/work/validation_{batch+2:02d}.npy", X[indices[8*batch:8*(batch+1)]])
np.save("/work/validation_indices.npy",np.r_[np.arange(8),indices])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/candidate_sha256.txt","w").write(digest)
print("fixed candidate SHA256",digest)
print("prepared 49 additional batches of eight disjoint calibration vectors")
