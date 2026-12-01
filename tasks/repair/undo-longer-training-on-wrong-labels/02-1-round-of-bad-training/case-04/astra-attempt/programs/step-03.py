# WHY: Estimate corruption signatures across weight-defined neuron strata, not activations.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=4, suppress=True, linewidth=170)
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
keep=[0,1,4,7]; lost=[2,5,8,9,10,11]; sinks=[3,6]
mu=A.mean(1); sd=A.std(1)
for name,stat in [('A mean',mu),('A std',sd),('B column std',B.std(0)),('B column range',np.ptp(B,axis=0))]:
    print("\nSTRATA",name,"boundaries",np.quantile(stat,np.linspace(0,1,5)))
    for ix in np.array_split(np.argsort(stat),4):
        print("n",len(ix),"Amean",mu[ix].mean(),"Astd",sd[ix].mean(),
              "\n B means",B[:,ix].mean(1),"\n B maximum",B[:,ix].max(1))
print("\nFc1 mean/std correlation",np.corrcoef(mu,sd)[0,1])
print("Fc1 skew quantiles",np.quantile(skew(A,axis=1),[0,.1,.5,.9,1]))
print("Fc1 row std quantiles",np.quantile(sd,[0,.1,.25,.5,.75,.9,1]))
print("B within init bound count",np.sum(np.max(np.abs(B),axis=0)<1/np.sqrt(128)))
for maskname,mask in [('all',np.ones(128,dtype=bool)),('Astd>.055',sd>.055),('Amean>-.015',mu>-.015),('B_range>.18',np.ptp(B,axis=0)>.18)]:
    X=B.T
    X=X-X[mask].mean(0)
    X=np.c_[np.ones(128),X]
    coef=np.linalg.lstsq(X[mask],mu[mask],rcond=None)[0]
    print(maskname,'n',sum(mask),'intercept',coef[0],'coefficients',coef[1:],
          'resid std',np.std(mu[mask]-X[mask]@coef))
print("fc1-bias fit coefficients vs B",np.linalg.lstsq(np.c_[np.ones(128),B.T],a,rcond=None)[0])
print("fc2 skew rows",skew(B,axis=1))
