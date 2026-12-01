# WHY: Fit only relationships among supplied weight statistics, comparing linear and Adam-motivated bounded drift models.
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
qs=np.linspace(.75,.95,41)
q=np.quantile(B,qs,axis=1).T
delta=np.array([(q[g[3]]-q[g[:3]].mean(0)).mean()/2 for g in groups])
t=delta.mean()
r=A.mean(1)
d=np.mean([B[g[3]]-B[g[:3]].mean(0) for g in groups],axis=0)
x=d-t
print("Group fc2 offset estimates",delta,"pooled",t)
linear=np.polyfit(x,r,1)
print("Linear slope/intercept",linear,"residual std",np.std(r-np.polyval(linear,x)))
def residual(p):
    intercept,cap,scale=p
    return r-intercept-cap*np.tanh(x/scale)
fit=least_squares(residual,[-.005,.03,.12],bounds=([-.1,0,.005],[.1,.2,2.]))
print("Free tanh intercept/cap/scale",fit.x,"residual std",np.std(fit.fun))
for cap in [t,1.25*t,1.5*t,2*t]:
    def obj(logscale):
        u=cap*np.tanh(x/np.exp(logscale))
        return np.var(r-u)
    sol=minimize_scalar(obj,bounds=(np.log(.005),np.log(2)),method="bounded")
    scale=np.exp(sol.x)
    u=cap*np.tanh(x/scale)
    print("Cap/scale",cap,scale,"repaired mean/std",np.mean(r-u),np.std(r-u),
          "u min/max",u.min(),u.max(),"corrected r range",(r-u).min(),(r-u).max())
# Check whether the linear residual outlier is supported by the bias statistic.
u=linear[0]*x
res=r-u
ix=np.argsort(res)[:8]
for i in ix:
    print("Low repaired row",i,"r",r[i],"d",d[i],"u",u[i],"r-u",res[i],"a-u",a[i]-u[i],
          "A centered norm",np.linalg.norm(A[i]-r[i]))
