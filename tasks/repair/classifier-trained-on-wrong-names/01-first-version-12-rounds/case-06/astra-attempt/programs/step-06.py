# WHY: Fit a descriptive relation between fc1 row means and fc2 weight contrasts, using weights only.
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
S=[0,1,2,4,5,7,8,9,11]; T=[3,6,10]
mS=B[S].mean(0); mT=B[T].mean(0); d=mT-mS; y=A.mean(1)
print("d quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Spearman A mean with d, mT",spearmanr(y,d).statistic,spearmanr(y,mT).statistic)
X=np.column_stack([np.ones(128),mS,mT])
coef=np.linalg.lstsq(X,y,rcond=None)[0]
print("linear coefficients [intercept,mS,mT]",coef, "R2",1-np.var(y-X@coef)/np.var(y))
def model(p):
    return p[0]+p[1]*np.tanh((d-p[2])/p[3])
fit=least_squares(lambda p:model(p)-y,[-.01,.03,.02,.1],
                  bounds=([-.1,0,-.2,.005],[.1,.1,.2,1]))
print("tanh fit [baseline,amplitude,center,width]",fit.x,
      "R2",1-np.var(y-model(fit.x))/np.var(y))
# Also measure a zero-centered saturating model, as suggested by a sign-based update.
fit0=least_squares(lambda p:p[0]+p[1]*np.tanh(d/p[2])-y,
                   [-.01,.03,.1],bounds=([-.1,0,.005],[.1,.1,1]))
pred=fit0.x[0]+fit0.x[1]*np.tanh(d/fit0.x[2])
print("zero-centered tanh fit [baseline,amplitude,width]",fit0.x,
      "R2",1-np.var(y-pred)/np.var(y))
print("Sorted by d: unit,d,fc1mean,prediction,residual")
for i in np.argsort(d):
    print(i,*np.round([d[i],y[i],pred[i],y[i]-pred[i]],4))
u=np.tanh(d/fit0.x[2])
v=u@np.column_stack([A,W["fc1_b"]])/(u@u)
print("Weight-regression direction: mean/std of weight coords, bias",v[:128].mean(),v[:128].std(),v[-1])
print("direction cosine with ones",v[:128].sum()/np.linalg.norm(v[:128])/np.sqrt(128))
np.savez("/work/drift_diagnostics.npz",d=d,u=u,v=v,fit=fit0.x,linear=coef)
