# WHY: Analyze EXECUTE results for the two already-built candidates; no weights are fitted or changed.
import numpy as np
R=np.load("/work/pass_1.npz")
D=np.load("/work/structure.npz"); Q=np.load("/work/reduction.npz")["Q"]
print("keys",R.files)
for name in ("linear","interpolated"):
    for j,p in enumerate(("A","B")):
        y=R[p+"__outputs"]
        yh=R[name+"__outputs"][:,:,j*4:j*4+4]
        for tag,sl in (("E",slice(None)),("F",slice(192,None))):
            yy=y[:,sl]; diff=yh[:,sl]-yy
            num=np.sum(diff**2,axis=(1,2))
            den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            print(name,p,tag,"NRMSE",np.sqrt(ratio),"upper95",np.sqrt(max(0,ratio+1.96*se)),
                  "max abs err",np.max(np.abs(diff)))
        print("source std",np.std(y,axis=(0,1)))
H=np.concatenate([R[p+"__state"][:,:,D[p+"_lin"]] for p in ("A","B")],axis=2)
leak=H-(H@Q)@Q.T
print("source constant-gate |h| max",np.max(np.abs(H)),"rms",np.sqrt(np.mean(H**2)))
print("outside shared linear subspace: rms",np.sqrt(np.mean(leak**2)),"max",np.max(np.abs(leak)))
for p in ("A","B"):
    h=R[p+"__state"][:,:,D[p+"_lin"]]
    print(p,"max linear state",np.max(np.abs(h)))
