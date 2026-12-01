import numpy as np
from scipy.special import ndtr, factorial
from scipy.optimize import brentq
def rect_mom(b,s):
    a=b/np.maximum(s,1e-15); p=ndtr(a); ph=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    mean=s*ph+b*p
    var=(s*s+b*b)*p+b*s*ph-mean*mean
    return mean,np.maximum(var,0),p
def cov_rect(V,b,order=20):
    s=np.sqrt(np.maximum(np.diag(V),1e-20)); a=b/s
    mean,var,p=rect_mom(b,s); ph=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    coeff=[s*p]; h0=np.ones_like(a); h1=-a
    for n in range(2,order+1):
        if n==2:h=h0
        elif n==3:h=h1
        else:
            h2=(-a)*h1-(n-3)*h0; h0,h1=h1,h2; h=h2
        coeff.append(s*ph*h/np.sqrt(float(factorial(n))))
    coeff=np.array(coeff); tail=(coeff[1:]**2).sum(0)
    coeff[1:]*=np.sqrt(np.maximum(var-coeff[0]**2,0)/np.maximum(tail,1e-20))
    R=np.clip(V/np.outer(s,s),-1,1); power=R.copy(); out=np.zeros_like(R)
    for co in coeff:
        out+=power*np.outer(co,co); power*=R
    return out
