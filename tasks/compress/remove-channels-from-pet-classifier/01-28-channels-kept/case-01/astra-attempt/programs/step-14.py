# WHY: Analyze the completed sanity pass only; do not select or alter weights from its results.
import numpy as np,hashlib
P=np.load("/work/pass_1.npz")
print("saved keys",P.files)
a=P["source__outputs"]; b=P["answer__outputs"]
h=P["source__fc1"]; j=P["answer__fc1"]
print("all returned values finite",all(np.isfinite(P[k]).all() for k in P.files))
print("source predictions",a.argmax(1))
print("candidate predictions",b.argmax(1))
print("prediction agreement",int(np.sum(a.argmax(1)==b.argmax(1))),"/",len(a))
print("logit RMSE",float(np.sqrt(np.mean((a-b)**2))))
print("fc1 relative Frobenius error",float(np.linalg.norm(h-j)/np.linalg.norm(h)))
D=np.load("/work/final_weight_diagnostics.npz")
print("weighted tensor squared-error fraction",
      float(D["errors"].sum()/D["constants"].sum()))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer_sha256.txt").read()
N=np.load("/work/answer.npz")
print("submission arrays",[(k,N[k].shape,str(N[k].dtype)) for k in N.files])
print("Frozen answer unchanged.")
