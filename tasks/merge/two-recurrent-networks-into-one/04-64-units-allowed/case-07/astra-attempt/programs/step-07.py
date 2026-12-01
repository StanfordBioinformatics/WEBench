# WHY: Measure the already-built candidate's errors using only EXECUTE results.
import numpy as np
D=np.load("/work/pass_1.npz"); L=np.load("/work/linear_analysis.npz")
print("keys",D.files)
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    Y=D[p+"__outputs"]; P=D["shared_linear__outputs"][:,:,sl]
    for name,ts in [("E",slice(None)),("F",slice(192,256))]:
        y=Y[:,ts]; pred=P[:,ts]; avg=y.mean(axis=(0,1))
        num=np.sum((pred-y)**2,axis=(1,2)); den=np.sum((y-avg)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "source RMS variation",np.sqrt(den.mean()/y.shape[1]),
              "max absolute error",np.max(abs(pred-y)))
    h=D[p+"__state"][:,:,L[p+"_lin"]]
    print(p,"constant-gate bank |state| quantiles",np.quantile(abs(h),[.5,.9,.99,.999,1]))
