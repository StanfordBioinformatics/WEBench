# WHY: Inspect whether the merge-contrast residual contains selective weight structure rather than a shared shift.
# Block name: residual_structure
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
T=[3,6,7];R=[i for i in range(12) if i not in T]
q=np.zeros(12);q[T]=.5;q[R]=-1/6
d=q@B[:,:128];m=A[:,:128].mean(1)
coef=np.linalg.lstsq(np.c_[np.ones(128),m],d,rcond=None)[0]
f=np.maximum(coef[0]+coef[1]*m,0)
r=d-f
print("linear coefficients",coef)
print("nonnegative shared-factor norm:",np.linalg.norm(f))
print("residual norm:",np.linalg.norm(r))
print("residual mean / incoming-mean coupling:",r.mean(),r@m)
print("residual incoming product norm:",np.linalg.norm(r@A))
print("top residual weights: neuron, fc1mean, contrast, shared factor, residual, three target weights")
for i in np.argsort(np.abs(r))[::-1][:30]:
    print(i,round(m[i],5),round(d[i],5),round(f[i],5),round(r[i],5),B[T,i])
print("residual energy at negative/nonnegative incoming means:",
      np.sum(r[m<0]**2),np.sum(r[m>=0]**2))
print("raw contrast energy at negative/nonnegative incoming means:",
      np.sum(d[m<0]**2),np.sum(d[m>=0]**2))
# Independent constrained rank-one factor estimate; objective compares weight statistics only.
def residual(p):
    return d-np.maximum(p[0]+p[1]*m,0)
fit=least_squares(residual,coef,bounds=([0,0],[np.inf,np.inf]))
print("nonnegative-factor LS coefficients:",fit.x,
      "residual norm:",np.linalg.norm(fit.fun))
for name,fac in [("clipped linear",f),("nonnegative LS",d-fit.fun)]:
    u=fac/np.linalg.norm(fac)
    v=np.r_[np.full(128,np.mean(u@A[:,:128])),u@A[:,-1]]
    D=np.outer(u,v)
    print(name,"incoming correction norm",np.linalg.norm(D),
          "row-mean change at neurons 16,51,60,126",D[[16,51,60,126],:128].mean(1))
