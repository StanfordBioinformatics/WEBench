# WHY: Report errors and state ranges from EXECUTE results, without fitting or running a network.
import numpy as np
d=np.load("/work/pass_1.npz")
print(d.files)
for j,p in enumerate(["A","B"]):
    y=d[p+"__outputs"]; pred=d["linear_merge__outputs"][:,:,4*j:4*j+4]
    for name,sl in [("all",slice(None)),("final",slice(192,256))]:
        a=y[:,sl]; e=pred[:,sl]-a; mu=a.mean(axis=(0,1))
        n=np.sum(e*e,axis=(1,2)); den=np.sum((a-mu)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/np.sqrt(len(n))/den.mean()
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "RMSE",np.sqrt(np.mean(e*e)),"source std",np.sqrt(np.mean((a-mu)**2)))
    lin=np.load("/work/"+p+"_blocks.npz")["lin"]
    h=d[p+"__state"][:,:,lin]
    n=d[p+"__new_gate"][:,:,lin]
    print(p,"linear state abs quantiles",np.quantile(abs(h),[.5,.9,.99,.999,1]))
    print(p,"linear candidate abs quantiles",np.quantile(abs(n),[.5,.9,.99,.999,1]))
