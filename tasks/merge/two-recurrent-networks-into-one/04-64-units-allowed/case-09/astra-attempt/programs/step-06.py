# WHY: Evaluate the already-built candidate using EXECUTE results; do not fit weights.
import numpy as np
P=np.load("/work/pass_1.npz")
L=np.load("/work/linear_parts.npz")
print("saved keys",P.files)
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    y=P[p+"__outputs"]; yh=P["answer__outputs"][:,:,sl]
    for label,ts in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,ts]; b=yh[:,ts]
        num=((a-b)**2).sum(axis=(1,2))
        den=((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
        rat=num.mean()/den.mean()
        se=np.std(num-rat*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,label,"normalized RMSE",np.sqrt(rat),
              "delta 95% upper",np.sqrt(max(0,rat+1.96*se)),
              "output std",np.sqrt(den.sum()/a.size),
              "max abs error",np.max(np.abs(a-b)))
    h=P[p+"__state"][:,:,L[p+"_L"]]
    print(p,"linear-block |h| max",np.max(np.abs(h)),
          "RMS",np.sqrt(np.mean(h*h)))
