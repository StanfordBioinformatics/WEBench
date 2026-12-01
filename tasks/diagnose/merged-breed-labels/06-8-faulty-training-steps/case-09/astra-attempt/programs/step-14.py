# WHY: Estimate robust output-weight locations and compare within-group contrasts, using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import skew,kurtosis
w=np.load('/work/source_weights.npz'); V=w['fc2_w']; b=w['fc2_b']
U=np.load('/work/head_svd.npz')['U']; groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print('raw row skewness',np.round(skew(V,axis=1),3))
for k in [0,3,6,10]:
    R=V-(V@U[:,:k])@U[:,:k].T
    mean=R.mean(1); Rc=R-mean[:,None]
    scale=Rc.std(1)
    Z=Rc/scale[:,None]
    def nl(par):
        rad,sd=np.exp(par)
        p=(ndtr((Z+rad)/sd)-ndtr((Z-rad)/sd))/(2*rad)
        return -np.log(np.maximum(p,1e-250)).sum()
    fit=minimize(nl,np.log([1.3,.6]),method='Nelder-Mead')
    rad,sd=np.exp(fit.x)
    loc=[]
    for row,mu,sc in zip(R,mean,scale):
        def obj(z):
            p=ndtr((row-z+rad*sc)/(sd*sc))-ndtr((row-z-rad*sc)/(sd*sc))
            return -np.log(np.maximum(p,1e-250)).sum()
        loc.append(minimize_scalar(obj,bounds=(mu-.03,mu+.03),method='bounded').x)
    loc=np.array(loc)
    print('\nrank',k,'density radius/sd',rad,sd,'loc',np.round(loc,5),
          'vs mean',np.round(loc-mean,5))
    for slope in [.4,.6,.8]:
        adj=loc+slope*V.std(1)+.02*b
        print('slope',slope,'within-group contrasts',
              [np.round(adj[g]-adj[g].mean(),5).tolist() for g in groups])
