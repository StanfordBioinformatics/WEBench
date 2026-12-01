# WHY: Summarize completed EXECUTE comparisons without changing or selecting weights.
import numpy as np
import hashlib
for group,sl in (("A",slice(0,8)),("B",slice(8,16))):
    refs=[]; preds=[]
    for p in range(6,11):
        r=np.load(f"/work/pass_{p}.npz")
        refs.append(r[group+"__outputs"])
        preds.append(r["answer__outputs"][:,sl])
    a=np.concatenate(refs); b=np.concatenate(preds)
    ac=a-a.mean(1,keepdims=True)
    bc=b-b.mean(1,keepdims=True)
    agree=np.argmax(a,axis=1)==np.argmax(b,axis=1)
    print(group,"argmax agreement",int(agree.sum()),"/",len(agree),
          "centered logit RMSE",float(np.sqrt(np.mean((ac-bc)**2))),
          "max centered difference",float(np.max(np.abs(ac-bc))))
with open("/work/answer.npz","rb") as f:
    print("answer SHA256",hashlib.sha256(f.read()).hexdigest())
print("No weights changed during validation.")
