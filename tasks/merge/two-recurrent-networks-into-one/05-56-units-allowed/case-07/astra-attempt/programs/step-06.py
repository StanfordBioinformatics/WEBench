# WHY: Analyze EXECUTE pass 1 outputs and states for validation only, without fitting or changing candidate weights.
import numpy as np
P=np.load("/work/pass_1.npz")
S=np.load("/work/structure.npz")
print("Saved fields:",P.files)
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]
    yh=P["answer__outputs"][:,:,j*4:j*4+4]
    h=P[p+"__state"]
    print("\n",p,"linear-state abs max",np.abs(h[:,:,S[p+"_lin"]]).max(),
          "linear-state RMS",np.sqrt(np.mean(h[:,:,S[p+"_lin"]]**2)))
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        yy=y[:,sl]; hh=yh[:,sl]
        mean=yy.mean(axis=(0,1))
        num=((hh-yy)**2).sum(axis=(1,2))
        den=((yy-mean)**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(name,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "source RMS variation",np.sqrt(den.sum()/yy.shape[0]/yy.shape[1]),
              "max absolute error",np.abs(hh-yy).max())
print("Shared candidate-state max",np.abs(P["answer__state"][:,:,:16]).max())
