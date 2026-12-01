# WHY: Summarize already-returned EXECUTE outputs; this code does not run a network or fit weights.
import numpy as np
S=[]; E=[]
for n in range(1,26):
    with np.load(f"/work/pass_{n}.npz") as z:
        if n==1:
            print("saved keys:",z.files)
        S.append(z["source__outputs"])
        E.append(z["answer__outputs"])
S=np.concatenate(S); E=np.concatenate(E)
s=S.argmax(1); e=E.argmax(1)
print("samples",len(s),"all outputs finite",np.isfinite(S).all() and np.isfinite(E).all())
print("source prediction counts",np.bincount(s,minlength=10))
print("edited prediction counts",np.bincount(e,minlength=10))
print("source-class: count, agreement, changed-to-9")
for k in range(10):
    m=s==k
    print(k,int(m.sum()),int(np.sum(m&(s==e))),int(np.sum(m&(e==9)&(s!=e))))
m=s!=5
print("non-5-source agreement",int(np.sum(m&(s==e))),"/",int(m.sum()))
print("all changed indices",np.flatnonzero(s!=e))
print("changes other than 5->9",[(int(i),int(s[i]),int(e[i])) for i in np.flatnonzero((s!=e)&~((s==5)&(e==9)))])
print("max absolute edited logit",np.abs(E).max())
# Independently recheck file integrity and rank; no modifications.
with np.load("/work/answer.npz") as z:
    print("submission keys",z.files)
    print("dtypes/shapes",[(k,z[k].dtype,z[k].shape) for k in z.files])
    print("update rank",np.linalg.matrix_rank(z["U"]@z["V"].T))
