# WHY: Compare the fixed candidates using saved EXECUTE results only.
import numpy as np
cases=[
 ("shifted","/work/shifted.npy",8,
  [(9,"gate_mean"),(10,"prior_gate_mean"),(11,"input"),(12,"head"),(13,"gate")]),
 ("synthetic","/work/synthetic.npy",14,
  [(15,"gate_mean"),(16,"prior_gate_mean"),(17,"input"),(18,"head"),(19,"gate")])
]
for label,path,sp,items in cases:
    X=np.load(path)
    src=np.load(f"/work/pass_{sp}.npz")
    T=src["source__outputs"]
    rt=np.sum((X-src["source__decoded"])**2,axis=1)
    print("\nSET",label,"source mean-decoded MSE",rt.mean())
    for p,name in items:
        z=np.load(f"/work/pass_{p}.npz")
        S=z[name+"__outputs"]
        dm=S[:,:8]-T[:,:8]
        dl=S[:,8:]-T[:,8:]
        K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
        dr=np.sum((X-z[name+"__decoded"])**2,axis=1)-rt
        print(name,"K mean",K.mean(),"K max",K.max(),
              "K q95",np.quantile(K,.95),
              "mean-decoded deterioration",dr.mean()/rt.mean(),
              "mu RMSE",np.sqrt(np.mean(dm*dm)),
              "logvar RMSE",np.sqrt(np.mean(dl*dl)))
        print("K per image",np.round(K,5))
