# WHY: Measure EXECUTE results against the four error criteria; do not choose or fit weights.
import numpy as np
p=np.load("/work/pass_1.npz")
print("Result keys:",p.files)
meta=np.load("/work/linear_parts.npz")
for si,s in enumerate(["A","B"]):
    y=p[s+"__outputs"]
    yh=p["shared_linear__outputs"][:,:,4*si:4*si+4]
    for label,sl in [("E",slice(None)),("F",slice(192,None))]:
        a,b=y[:,sl],yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        rat=num.mean()/den.mean()
        se=np.std(num-rat*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        print(s,label,"relative RMS",np.sqrt(rat),"95% upper",np.sqrt(rat+1.96*se),
              "per-sequence numerator",num,"denominator",den)
    h=p[s+"__state"][:,:,meta[s+"_lin"]]
    print(s,"constant-gate state |h| max",abs(h).max(),
          "RMS",np.sqrt(np.mean(h*h)),"abs quantiles",np.quantile(abs(h),[.5,.9,.99,.999]))
