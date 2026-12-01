# WHY: Analyze EXECUTE results for the already-built candidates; this performs no fitting or network evaluation.
import numpy as np
D=np.load("/work/pass_1.npz")
print("keys",D.files)
for name in ("shared_linear","separate_linear"):
    for j,p in enumerate(("A","B")):
        y=D[p+"__outputs"]; yh=D[name+"__outputs"][:,:,4*j:4*j+4]
        for label,sl in (("E",slice(None)),("F",slice(192,None))):
            yy=y[:,sl]; ee=yh[:,sl]-yy
            num=np.sum(ee**2,axis=(1,2))
            den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            upper=np.sqrt(max(0,ratio+1.96*se))
            print(name,p,label,"error",np.sqrt(ratio),"upper95",upper,
                  "absolute rms",np.sqrt(np.mean(ee**2)),
                  "reference rms centered",np.sqrt(np.mean((yy-yy.mean(axis=(0,1)))**2)))
for p in ("A","B"):
    s=np.load("/work/structure_"+p+".npz")
    h=D[p+"__state"][:,:,s["aux"]]
    print(p,"aux abs quantiles",np.quantile(np.abs(h),[0.5,.9,.99,1]),
          "core abs max",np.max(np.abs(D[p+"__state"][:,:,s["core"]])))
