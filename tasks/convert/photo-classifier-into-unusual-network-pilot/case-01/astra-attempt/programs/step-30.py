# WHY: Summarize existing EXECUTE results and verify final-file integrity.
# This does not evaluate a network or change any weights.
import numpy as np
import hashlib
total=correct=ties=0
for p in [6,7,8]:
    z=np.load(f"/work/pass_{p}.npz")
    sk=[k for k in z.files if "source" in k and "outputs" in k][0]
    tk=[k for k in z.files if "answer" in k and "outputs" in k][0]
    s=z[sk];t=z[tk]
    tie=t[:,0]==t[:,1]
    ok=(np.argmax(s,axis=1)==np.argmax(t,axis=1)) & ~tie
    print("pass",p,"agreement",int(ok.sum()),"/",len(ok),"ties",int(tie.sum()))
    total+=len(ok);correct+=int(ok.sum());ties+=int(tie.sum())
print("final diagnostic agreement",correct,"/",total,"=",correct/total)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
expected=open("/work/final_answer.sha256").read().strip()
print("checked and measured answer unchanged:",digest==expected)
assert digest==expected
