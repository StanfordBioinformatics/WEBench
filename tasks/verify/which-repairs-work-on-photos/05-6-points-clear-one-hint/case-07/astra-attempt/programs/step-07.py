# WHY: Test a weight-decay reversal hypothesis on an almost-unchanged row and infer edit scaling from weights alone.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
row=2
old=A[row].astype(np.float32).copy()
c=np.float32(1-1e-3*5e-4)
for _ in range(392):
    old=(old/c).astype(np.float32)
reverse_delta=old.astype(np.float64)-A[row]
verify=old.copy()
for _ in range(392):
    verify=(verify*c).astype(np.float32)
print("decay multiplier",c,"inverse consistency",np.max(np.abs(verify.astype(np.float64)-A[row])))
print("reverse delta norm",np.linalg.norm(reverse_delta))
for j in [2,4]:
    D=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    _,s,v=np.linalg.svd(D,full_matrices=False)
    v=v[:12]
    pred=reverse_delta@v.T@v
    t=D[row]@pred/(pred@pred)
    print("cand",j,"inferred strength",t,"relative residual",np.linalg.norm(D[row]-t*pred)/np.linalg.norm(D[row]))
    print("first row values / delta",A[row,:12],D[row,:12])
# Check whether output-layer differences share a simple scaling plus low-rank damage.
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for t in [.5,.54,.55,1/1.85,1/1.86,1/1.87,1/1.9]:
    E=D2[2]-t*D2[4]
    print("output residual vs cand4 scale",t,
          "weight sv",np.linalg.svd(E[:,:128],compute_uv=False),
          "bias",E[:,128])
