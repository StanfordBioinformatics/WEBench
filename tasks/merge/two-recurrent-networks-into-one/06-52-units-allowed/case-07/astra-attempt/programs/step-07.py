# WHY: Evaluate the already-fixed candidate using EXECUTE results; no weights are fitted or modified.
import numpy as np
D=np.load("/work/pass_1.npz")
P=np.load("/work/linear_parts.npz")
print("Saved fields:",D.files)
for j,p in enumerate(["A","B"]):
    y=D[p+"__outputs"]
    yh=D["answer__outputs"][:,:,4*j:4*j+4]
    h=D[p+"__state"]
    L=P[p+"_L"]
    print(p,"linear-state abs quantiles",np.quantile(abs(h[:,:,L]),[.5,.9,.99,1]))
    for name,sl in [("all",slice(None)),("final",slice(192,256))]:
        yy=y[:,sl]; pp=yh[:,sl]
        num=np.sum((pp-yy)**2,axis=(1,2))
        den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.sum()/den.sum()
        delta=num-ratio*den
        se=np.std(delta,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"error",np.sqrt(ratio),"95%-upper",np.sqrt(ratio+1.96*se),
              "output std",np.sqrt(np.mean((yy-yy.mean(axis=(0,1)))**2)),
              "max abs error",abs(pp-yy).max())
