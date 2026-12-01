# WHY: Analyze only EXECUTE-returned outputs and states for the already constructed candidate.
import numpy as np
D=np.load("/work/pass_1.npz"); P=np.load("/work/linear_parts.npz")
print("Saved keys",D.files)
for p,sl in (("A",slice(0,4)),("B",slice(4,8))):
    y=D[p+"__outputs"]; yh=D["answer__outputs"][:,:,sl]
    for name,t in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,t]; b=yh[:,t]; mean=a.mean(axis=(0,1))
        num=np.sum((a-b)**2,axis=(1,2)); den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "per-sequence",np.sqrt(num/den),"variance",den.mean()/a.shape[1])
    h=D[p+"__state"][:,:,P[p+"_C"]]
    print(p,"reservoir |h| max",abs(h).max(),"RMS",np.sqrt(np.mean(h*h)),
          "absolute quantiles",np.quantile(abs(h),[.5,.9,.99,.999]))
print("Candidate linear state max",abs(D["answer__state"][:,:,31:46]).max())
