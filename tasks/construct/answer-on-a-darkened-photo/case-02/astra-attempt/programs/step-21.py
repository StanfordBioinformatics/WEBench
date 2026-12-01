# WHY: Analyze completed EXECUTE results and verify submission integrity; no weights are changed.
import numpy as np, hashlib
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("saved result keys",p1.files,p2.files)
a=p1[p1.files[0]]
b=p2[p2.files[0]]
a=np.asarray(a).reshape(8,10)
b=np.asarray(b).reshape(8,10)
print("candidate argmax",np.argmax(a,axis=1))
print("source dark argmax",np.argmax(b,axis=1))
print("diagnostic agreement",int(np.sum(np.argmax(a,1)==np.argmax(b,1))),"/ 8")
print("finite outputs",np.isfinite(a).all(),np.isfinite(b).all())
current=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
frozen=open("/work/frozen_answer.sha256").read().strip()
print("submission unchanged",current==frozen)
assert current==frozen
