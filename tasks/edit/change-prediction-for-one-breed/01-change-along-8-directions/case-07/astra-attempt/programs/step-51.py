# WHY: Audit returned EXECUTE outputs and submission tensors; do not evaluate or tune a network.
import numpy as np, hashlib
m=np.load("/work/measured.npz")
z0=m["logits"]
z1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [43,44,45]])
p0=z0.argmax(1)
p1=z1.argmax(1)
eligible=(m["breeds"]==8)&(p0==2)
close=(m["breeds"]>=9)&(m["breeds"]<=11)
unrelated=(m["breeds"]<8)|(m["breeds"]>=12)
print("Eligible target success:",int(np.sum(p1[eligible]==3)),"/",int(eligible.sum()))
print("Close retention:",int(np.sum(p1[close]==p0[close])),"/",int(close.sum()))
print("Unrelated retention:",int(np.sum(p1[unrelated]==p0[unrelated])),"/",int(unrelated.sum()))
print("Changed predictions:",[(int(i),int(m["breeds"][i]),int(p0[i]),int(p1[i]))
                              for i in np.flatnonzero(p0!=p1)])
q=np.load("/work/answer.npz")
for name in q.files:
    print(name,q[name].shape,q[name].dtype,"finite",np.isfinite(q[name]).all(),
          "max abs",np.abs(q[name]).max())
print("Update rank:",np.linalg.matrix_rank(q["U"]@q["V"]))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
