# WHY: Compare head-matrix projections onto directions supplied by candidate factors; these are weight-to-weight products, not image evaluations.
import numpy as np
H=np.load("/work/heads.npz");D=np.load("/work/dirs.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for vname in ["v1","v9"]:
    v=D[vname]
    print("\nDirection",vname)
    for name in ["A","A0","A1","A2","A4","A6","A7","A8","A9"]:
        p=H[name]@v
        print(name,"quantiles",np.quantile(p,[0,.1,.25,.5,.75,.9,1]),
              "mean",p.mean(),"std",p.std())
        if name in ["A1","A9"]:
            print("sorted projection",np.sort(p))
# Compare dominant edit left vectors with source output-weight group contrasts.
B=H["B"]
sinks=[0,7,8];others=[i for i in range(12) if i not in sinks]
c=B[others,:128].mean(axis=0)-B[sinks,:128].mean(axis=0)
for j in [1,4,9]:
    u=D[f"u{j}"]
    print("A edit",j,"cosine with suppressed-vs-sink output contrast",
          u@c/(np.linalg.norm(u)*np.linalg.norm(c)))
