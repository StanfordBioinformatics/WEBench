# WHY: Summarize existing EXECUTE results only; do not run or adjust a network.
import numpy as np, hashlib
src = np.load("/work/source_records.npz")
old = src["outputs"][:36]
new = np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [25,26,27]])
nh = np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__hidden"] for i in [25,26,27]])
breed = np.load("/work/example_info.npz")["breed"].astype(int)
p0,p1 = old.argmax(1),new.argmax(1)
print("Target original logits:\n", np.round(old[:4],3))
print("Target edited logits:\n", np.round(new[:4],3))
print("Target predictions:", p0[:4].tolist(), "->",p1[:4].tolist())
eligible = p0[:4] == 2
print("Eligible target successes:", int(np.sum(p1[:4][eligible]==3)), "/",int(eligible.sum()))
print("Close retained:", int(np.sum(p0[4:12]==p1[4:12])), "/ 8")
print("Unrelated retained:", int(np.sum(p0[12:]==p1[12:])), "/ 24")
print("Changed non-target examples:",
      [(int(i),int(breed[i]),int(p0[i]),int(p1[i])) for i in range(4,36) if p0[i]!=p1[i]])
print("Measured old unit-7 activation maximum:", float(src["hidden"][:,7].max()))
print("Measured edited unit-7 target activations:", np.round(nh[:4,7],3))
print("Measured edited unit-7 non-target activations:", np.round(nh[4:,7],3))
other = np.arange(128)!=7
print("Max measured change in other hidden units:", np.max(np.abs(nh[:,other]-src["hidden"][:36,other])))
print("Answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
