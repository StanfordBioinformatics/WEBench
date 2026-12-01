# WHY: Analyze the already-frozen candidate's EXECUTE results, without selecting or changing weights.
import numpy as np, hashlib
R=np.load("/work/pass_1.npz")
print("Result keys:",R.files)
a=R["source__outputs"]; b=R["answer__outputs"]
pa=np.argmax(a,axis=1); pb=np.argmax(b,axis=1)
print("Source predictions:",pa)
print("Candidate predictions:",pb)
print("Synthetic prediction agreement:",int(np.sum(pa==pb)),"of",len(pa))
ac=a-a.mean(axis=1,keepdims=True); bc=b-b.mean(axis=1,keepdims=True)
print("Centered logit cosine per sample:",
      np.round(np.sum(ac*bc,axis=1)/(np.linalg.norm(ac,axis=1)*np.linalg.norm(bc,axis=1)),4))
print("Relative fc1 diagnostic norm error:",
      np.linalg.norm(R["source__fc1"]-R["answer__fc1"])/np.linalg.norm(R["source__fc1"]))
print("All EXECUTE results finite:",all(np.isfinite(R[k]).all() for k in R.files))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read().strip()
print("Frozen answer unchanged:",digest)
print("No accuracy test on natural photographs was available.")
