# WHY: Report held-out EXECUTE errors and verify the unchanged submission's numerical constraints.
import numpy as np
A=np.load("/work/answer.npz"); B=np.load("/work/linear.npz")
assert set(A.files)=={"W_ih","W_hh","b_ih","b_hh","V","c"}
assert all(np.array_equal(A[k],B[k]) for k in A.files)
for k in A.files:
    assert A[k].dtype==np.float64
    assert np.all(np.isfinite(A[k])) and np.max(np.abs(A[k]))<=1e8
print("Unchanged analytic design; parameter count:",sum(A[k].size for k in A.files))
print("Maximum weight magnitude:",max(np.max(np.abs(A[k])) for k in A.files))
ys={"A":[],"B":[]}; hats=[]
for n in range(1,5):
    R=np.load(f"/work/pass_{n}.npz")
    for p in ys: ys[p].append(R[p+"__outputs"])
    hats.append(R[("linear" if n==1 else "answer")+"__outputs"])
hat=np.concatenate(hats)
report={}
for j,p in enumerate(("A","B")):
    y=np.concatenate(ys[p])
    for tag,sl in (("E",slice(None)),("F",slice(192,256))):
        target=y[:,sl]
        diff=hat[:,sl,4*j:4*j+4]-target
        num=np.sum(diff**2,axis=(1,2))
        den=np.sum((target-target.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[tag+"_"+p]=(float(np.sqrt(ratio)),float(upper))
        print(tag+"_"+p,"NRMSE =",np.sqrt(ratio),"upper 95% =",upper)
print("Independent sequences:",len(hat),"length:",hat.shape[1])
with open("/work/validation.txt","w") as f:
    f.write("Fixed analytic near-linear design, EXECUTE passes 1-4, 16 sequences.\n")
    for k,v in report.items(): f.write(f"{k}: NRMSE={v[0]:.10g}, upper95={v[1]:.10g}\n")
