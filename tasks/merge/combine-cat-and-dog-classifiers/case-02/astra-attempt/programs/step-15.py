# WHY: Summarize diagnostics only and verify that no weights changed after EXECUTE.
import numpy as np, hashlib, json
p="/work/answer.npz"
expected=open("/work/answer.sha256").read().strip()
actual=hashlib.sha256(open(p,"rb").read()).hexdigest()
assert actual==expected
a=[];b=[];c=[]
for i in range(1,5):
    z=np.load(f"/work/pass_{i}.npz")
    print("pass",i,"keys",z.files)
    a.append(z["source_a__outputs"])
    b.append(z["source_b__outputs"])
    c.append(z["answer__outputs"])
a=np.concatenate(a);b=np.concatenate(b);c=np.concatenate(c)
ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
reference=np.concatenate([ac,bc],axis=1)
summary={
    "inputs":int(len(c)),
    "candidate_outputs_finite":bool(np.isfinite(c).all()),
    "weights_unchanged":actual==expected,
    "cat_head_argmax_agreement":float(np.mean(c[:,:6].argmax(1)==a.argmax(1))),
    "dog_head_argmax_agreement":float(np.mean(c[:,6:].argmax(1)==b.argmax(1))),
    "centered_source_concatenation_argmax_agreement":float(np.mean(c.argmax(1)==reference.argmax(1))),
    "accuracy_measured":False
}
json.dump(summary,open("/work/diagnostics.json","w"),indent=2)
print(summary)
