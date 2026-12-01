# WHY: Measure errors of already-built candidates and summarize EXECUTE states without evaluating networks or fitting parameters.
import numpy as np
P=np.load("/work/pass_1.npz")
L=np.load("/work/linear_banks.npz")
print("Saved keys:",P.files)
for name in ["preserve_A","preserve_B"]:
    for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
        y=P[p+"__outputs"]; yh=P[name+"__outputs"][:,:,sl]
        for label,ts in [("E",slice(None)),("F",slice(192,None))]:
            a=y[:,ts]; b=yh[:,ts]
            num=np.sum((a-b)**2,axis=(1,2))
            den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
            print(name,p,label,"NRMSE",np.sqrt(ratio),
                  "approx95upper",np.sqrt(max(0,ratio+1.96*se)))
for p in ["A","B"]:
    h=P[p+"__state"][:,:,L[p+"_lin"]]
    print(p,"linear-bank state max",np.max(np.abs(h)),"rms",np.sqrt(np.mean(h*h)),
          "outputs RMS",np.sqrt(np.mean(P[p+"__outputs"]**2)))
