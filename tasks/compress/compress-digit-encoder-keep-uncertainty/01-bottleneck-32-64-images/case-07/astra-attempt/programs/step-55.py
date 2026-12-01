# WHY: Analyze saved EXECUTE results for the unchanged candidates on the eight shifted inputs.
import numpy as np
X = np.load("/work/robust_all.npy")
passes = [np.load("/work/pass_49.npz"),np.load("/work/pass_50.npz")]
def data(name,field):
    return np.concatenate([p[name+"__"+field] for p in passes])
t=data("source","outputs")
mu,lv=t[:,:8],t[:,8:]
rt=((X-data("source","decoded"))**2).sum(axis=1)
print("Shifted-input source deterministic reconstruction mean:",rt.mean())
for name in ["c03_head","c06_unshrunk","c11_rowmetric"]:
    o=data(name,"outputs")
    dm=o[:,:8]-mu
    dl=o[:,8:]-lv
    k=(np.expm1(-dl)+dm**2*np.exp(-o[:,8:])+dl).sum(axis=1)/16
    dr=((X-data(name,"decoded"))**2).sum(axis=1)-rt
    print(name, "KL mean",k.mean(),"KL max",k.max(),
          "deterministic relative deterioration",dr.mean()/rt.mean(),
          "individual KL",k)
