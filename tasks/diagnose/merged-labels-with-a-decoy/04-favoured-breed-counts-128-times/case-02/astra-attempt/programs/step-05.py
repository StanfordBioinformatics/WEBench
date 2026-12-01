# WHY: Compute weight-only suppression diagnostics, accounting for differing row scales.
import numpy as np
from scipy.stats import skew,kurtosis
D=np.load("/work/weights_copy.npz")
w=D["fc2_w"]; v=D["fc1_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=210)
print("label, mean, variance, skew, kurtosis, top5mean, top10mean, top20mean, globally-largest count")
print(np.column_stack([np.arange(12),w.mean(1),w.var(1),skew(w,axis=1),kurtosis(w,axis=1),
                       np.sort(w,axis=1)[:,-5:].mean(1),np.sort(w,axis=1)[:,-10:].mean(1),
                       np.sort(w,axis=1)[:,-20:].mean(1),np.bincount(w.argmax(0),minlength=12)]))
for g in groups:
    print("group",g)
    for j in g:
        others=[k for k in g if k!=j]
        m=w[j]-w[others].max(0)
        print(j,"best weight in group",sum(m>0),"margin quantiles",
              np.quantile(m,[.5,.75,.9,.95,1]),"top 10 margins",np.sort(m)[-10:].mean())
# Weight-moment relationship among nonfavored rows; not fitted to any network behavior.
donors=[0,2,3,4,5,6,7,10,11]
X=np.column_stack([np.ones(12),w.var(1)])
coef=np.linalg.lstsq(X[donors],w.mean(1)[donors],rcond=None)[0]
adj=w.mean(1)-X@coef
print("mean/variance weight relationship intercept, slope",coef)
print("offset residuals",adj)
print("donor residual standard deviation",adj[donors].std(ddof=2))
for g in groups:
    src=[j for j in g if j in donors]
    rest=[j for j in donors if j not in src]
    cf=np.linalg.lstsq(X[rest],w.mean(1)[rest],rcond=None)[0]
    print("leave group",g,"out; offsets",w.mean(1)[src]-X[src]@cf)
# Shift-sensitive, scale-adjusted summaries of each row's weight distribution.
for t in [5,10,15,20,30,40]:
    z=t*w
    mx=z.max(1)
    score=(mx+np.log(np.exp(z-mx[:,None]).mean(1)))/t
    print("log-mean-exp weight statistic, t",t,score)
