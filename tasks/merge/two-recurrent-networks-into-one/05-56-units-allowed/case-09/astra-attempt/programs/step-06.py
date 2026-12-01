# WHY: Analyze only EXECUTE-returned outputs and states; no network execution or parameter fitting.
import numpy as np
D=np.load("/work/pass_1.npz")
print("saved keys",D.files)
for p,off in [("A",0),("B",4)]:
    y=D[p+"__outputs"]; yh=D["linear_shared__outputs"][:,:,off:off+4]
    for name,sl in [("all",slice(None)),("final",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        R=num.mean()/den.mean()
        se=np.std(num-R*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"error",np.sqrt(R),"95% upper",np.sqrt(R+1.96*se),
              "rmse",np.sqrt(np.mean((a-b)**2)),"source std",np.sqrt(np.mean((a-a.mean(axis=(0,1)))**2)))
    I=np.load("/work/"+p+"_indices.npz"); lin=I["lin"]
    h=D[p+"__state"][:,:,lin]
    print(p,"linear-state abs percentiles",np.quantile(abs(h),[.5,.9,.99,.999,1]),
          "peak per sequence",np.max(abs(h),axis=(1,2)))
