# WHY: Analyze saved EXECUTE outputs and copy an existing, unchanged candidate to the submission path.
import numpy as np, shutil, hashlib
N=2.722005621256529
parts=[np.load(f"/work/pass_{k}.npz") for k in range(1,29)]
src=np.concatenate([p["source__outputs"] for p in parts])
pred=np.concatenate([p["keep_cancel__outputs"] for p in parts])
sq=np.mean((pred-src)**2,axis=1)
n=len(sq)
rms=np.sqrt(sq.mean())/N
rms_upper=np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N
disagree=np.argmax(pred,axis=1)!=np.argmax(src,axis=1)
tail=np.sqrt(sq)/N>.1
print("vectors",n,"relative RMS",rms,"95% RMS upper",rms_upper)
print("class disagreements",disagree.sum(),"tail events",tail.sum(),
      "max relative error",np.sqrt(sq.max())/N)
shutil.copyfile("/work/keep_cancel.npz","/work/answer.npz")
print("Selected prebuilt keep_cancel, SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
