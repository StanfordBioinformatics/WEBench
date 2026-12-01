# WHY: Evaluate saved EXECUTE outputs and state magnitudes; this does not run or fit a network.
import numpy as np
p=np.load("/work/pass_1.npz")
a=np.load("/work/linear_analysis.npz")
for j,s in enumerate(["A","B"]):
    y=p[s+"__outputs"]
    yh=p["answer__outputs"][:,:,4*j:4*j+4]
    for label,start in [("E",0),("F",192)]:
        yy=y[:,start:]; hh=yh[:,start:]
        mu=yy.mean(axis=(0,1),keepdims=True)
        num=np.sum((hh-yy)**2,axis=(1,2))
        den=np.sum((yy-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.95996398454*se))
        print(s,label,"error",np.sqrt(ratio),"upper95",upper,
              "sequence RMS errors",np.sqrt(num/den))
    h=p[s+"__state"][:,:,a[s+"_lin"]]
    print(s,"constant-gate states: RMS",np.sqrt(np.mean(h*h)),
          "max abs",np.max(np.abs(h)),
          "abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,.999]))
    nh=p[s+"__state"][:,:,a[s+"_non"]]
    nch=p["answer__state"][:,:,16+16*j:32+16*j]
    print(s,"preserved nonlinear state RMS difference",np.sqrt(np.mean((nh-nch)**2)))
