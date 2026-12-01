# WHY: Analyze saved EXECUTE results for the already constructed candidate.
import numpy as np
v=np.load("/work/pass_1.npz"); p=np.load("/work/linear_parts.npz")
print("Saved keys:",v.files)
for ip,name in enumerate(["A","B"]):
    y=v[name+"__outputs"]; yh=v["answer__outputs"][:,:,ip*4:(ip+1)*4]
    print("\nSource",name)
    for label,sl in [("all",slice(None)),("final quarter",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(label,"NRMSE",np.sqrt(ratio),"upper95",np.sqrt(max(0,ratio+1.96*se)),
              "max abs error",np.max(abs(a-b)))
    L=p[name+"_L"]; N=p[name+"_N"]
    h=v[name+"__state"]
    cand=v[name+"__new_gate"][:,:,L]
    print("linear-subsystem state: max",abs(h[:,:,L]).max(),"RMS",np.sqrt(np.mean(h[:,:,L]**2)))
    print("linear-subsystem candidate max",abs(cand).max(),
          "quantiles",np.quantile(abs(cand),[.5,.95,.99,.999]))
    delta=h[:,:,N]-v["answer__state"][:,:,16+ip*14:30+ip*14]
    print("fully gated state differences: RMS",np.sqrt(np.mean(delta**2)),"max",abs(delta).max())
