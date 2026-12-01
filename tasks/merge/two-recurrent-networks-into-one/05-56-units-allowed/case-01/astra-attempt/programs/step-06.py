# WHY: Analyze the fixed candidate's EXECUTE results; compute errors and diagnostics only.
import numpy as np
p=np.load("/work/pass_1.npz")
s=np.load("/work/structure.npz")
d=np.load("/work/merge_design.npz")
print("result keys",p.files)
for j,name in enumerate(["A","B"]):
    y=p[name+"__outputs"]
    yh=p["answer__outputs"][:,:,4*j:4*j+4]
    h=p[name+"__state"][:,:,s[name+"_lin"]]
    ht=p["answer__state"][:,:,:16]@d["U"][j*48:(j+1)*48].T/d["scale"]
    print(name,"linear state abs max",abs(h).max(),"rms",np.sqrt(np.mean(h*h)),
          "linear reconstruction relative",np.linalg.norm(ht-h)/np.linalg.norm(h))
    for desc,sl in [("all",slice(None)),("final",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        R=num.mean()/den.mean()
        se=np.std(num-R*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(name,desc,"relative error",np.sqrt(R),"upper95",np.sqrt(R+1.96*se),
              "per-sequence",np.sqrt(num/den))
