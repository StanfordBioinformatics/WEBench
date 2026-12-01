# WHY: Identify possible checkpoint-difference edits using monotonic weight signs and float32 quantization, using weights only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
base=np.load("/work/family_analysis.npz")["base2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
lost=[1,2,3,4,6,8,9,10,11]
families={"A":D2[4]/1.09,"B":D2[3]/1.6,"C":base}
for name,D in families.items():
    print("\nFamily",name)
    for r in lost:
        print(r,"min/mean/max",D[r].min(),D[r].mean(),D[r].max(),
              "negative fraction",np.mean(D[r]<0))
    for c in [0.5,0.625,0.8,1.0,1.25,1.6,2.0]:
        E=B+c*D
        err=E-E.astype(np.float32).astype(np.float64)
        print("scale",c,"float32 residual norm",np.linalg.norm(err),"max",np.max(np.abs(err)),
              "near exact fraction",np.mean(np.abs(err)<1e-13))
    scales=np.arange(1,401)/160
    errs=[]
    for c in scales:
        E=B+c*D
        errs.append(np.linalg.norm(E-E.astype(np.float32).astype(np.float64)))
    inds=np.argsort(errs)[:12]
    print("Best quantization scales",[(float(scales[i]),float(errs[i])) for i in inds])
