# WHY: Measure errors and activation magnitudes from EXECUTE results only; no fitting or network evaluation.
import numpy as np
d=np.load("/work/pass_1.npz"); s=np.load("/work/linear_parts.npz")
print("keys",d.files)
for j,p in enumerate(("A","B")):
    y=d[p+"__outputs"]; yh=d["answer__outputs"][:,:,j*4:j*4+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        yy=y[:,sl]; err=yh[:,sl]-yy
        num=np.sum(err**2,axis=(1,2)); den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        print(p,name,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "max abs error",np.max(np.abs(err)),"output rms centered",np.sqrt(den.mean()/yy.shape[1]/4))
    for k in ("state","new_gate"):
        x=d[p+"__"+k][:,:,s[p+"_l"]]
        print(p,"linear",k,"rms",np.sqrt(np.mean(x*x)),"max",np.max(np.abs(x)))
