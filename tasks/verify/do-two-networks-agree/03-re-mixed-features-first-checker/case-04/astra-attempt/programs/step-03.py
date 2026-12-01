# WHY: Compare symbolic pre-activation expressions and their bounds, not activations at inputs.
import numpy as np
S = np.load("/work/symbolic.npz")
C = np.load("/work/answer.npz")
for l in (1,2,3):
    D = S[f"defs{l}"]
    counts = np.count_nonzero(D, axis=1)
    print("layer", l, "definition support min/median/max", counts.min(),np.median(counts),counts.max())
    for n in ("A","B"):
        lb,ub = S[f"{n}_lb{l}"], S[f"{n}_ub{l}"]
        print(n, "bound extrema", lb.min(),lb.max(),ub.min(),ub.max(),
              "near-zero bounds", sorted(np.abs(np.r_[lb,ub]))[:12])
l=2
pa,pb = S["A_pre2"],S["B_pre2"]
qa = pa / np.max(np.abs(pa),axis=1,keepdims=True)
qb = pb / np.max(np.abs(pb),axis=1,keepdims=True)
for i in [1,3,4,8,10,11,12,14,19,20]:
    errs = np.max(np.abs(qb-qa[i]),axis=1)
    j=int(np.argmin(errs))
    # Fit a proportionality using only weights / symbolic coefficients.
    scale = np.dot(pb[j],pa[i])/np.dot(pb[j],pb[j])
    d = pa[i]-scale*pb[j]
    inds=np.flatnonzero(np.abs(d)>1e-8)
    print("A",i,"closest B",j,"normalized error",errs[j],"ratio",scale,
          "diff support",len(inds),"bounds A",S["A_lb2"][i],S["A_ub2"][i],
          "bounds B",S["B_lb2"][j],S["B_ub2"][j])
    print("differences",[(int(k),float(d[k]),float(pa[i,k]),float(pb[j,k])) for k in inds[:12]])
print("Layer1 active units and affine expressions:")
for n in ("A","B"):
    for i in np.flatnonzero(C[n.lower()+"_kind"][0]==1):
        print(n,int(i), "b",W[n+"_b1"][i],"L1 weight",np.abs(W[n+"_W1"][i]).sum())
