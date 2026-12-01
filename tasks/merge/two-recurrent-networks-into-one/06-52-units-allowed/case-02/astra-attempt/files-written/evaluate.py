
import numpy as np
def report(truth,pred,label):
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        t=truth[:,sl]; y=pred[:,sl]
        n=((y-t)**2).sum(axis=(1,2))
        d=((t-t.mean(axis=(0,1)))**2).sum(axis=(1,2))
        r=n.mean()/d.mean()
        se=np.std(n-r*d,ddof=1)/np.sqrt(len(n))/d.mean()
        print(name+"_"+label,"estimate",float(np.sqrt(r)),
              "upper95",float(np.sqrt(max(0,r+1.96*se))),"n",len(n))
