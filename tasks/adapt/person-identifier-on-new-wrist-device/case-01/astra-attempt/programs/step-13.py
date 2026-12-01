# WHY: Analyze already-returned EXECUTE outputs and labels for reporting only; verify the frozen candidate is unchanged.
import numpy as np, hashlib
source_outputs=[]
candidate_outputs=[]
for i in range(1,8):
    r=np.load(f"/work/pass_{i}.npz")
    if i==1:
        print("Result keys",r.files)
    source_outputs.append(r["source__outputs"])
    candidate_outputs.append(r["answer__outputs"])
s=np.concatenate(source_outputs,axis=0)
c=np.concatenate(candidate_outputs,axis=0)
y=np.load("/work/fewshot_y.npy").astype(int)
sp=np.argmax(s,axis=1)
cp=np.argmax(c,axis=1)
print("Windows",len(y))
print("Source correct",int(np.sum(sp==y)),"accuracy",float(np.mean(sp==y)))
print("Candidate correct",int(np.sum(cp==y)),"accuracy",float(np.mean(cp==y)))
print("All returned logits finite",bool(np.isfinite(s).all() and np.isfinite(c).all()))
expected=open("/work/fixed_candidate.sha256").read().strip()
actual=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert actual==expected
print("Candidate unchanged:",actual)
