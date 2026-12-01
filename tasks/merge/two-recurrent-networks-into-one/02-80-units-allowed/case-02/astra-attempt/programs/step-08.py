# WHY: Analyze EXECUTE results only; compute validation errors and map diagnostics without fitting.
import numpy as np
D=np.load("/work/pass_1.npz"); Q=np.load("/work/blocks.npz")
print("saved keys",D.files)
def report(y,pred):
    for name,sl in [("all",slice(None)),("final quarter",slice(192,None))]:
        a=y[:,sl]; b=pred[:,sl]
        n=((a-b)**2).sum(axis=(1,2))
        d=((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std(n-ratio*d,ddof=1)/(np.sqrt(len(n))*d.mean())
        print(name,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "max abs error",np.max(abs(a-b)))
for p,j in [("A",0),("B",4)]:
    print(p)
    report(D[p+"__outputs"],D["answer__outputs"][:,:,j:j+4])
    h=D[p+"__state"][:,:,Q[p+"_lin"]]
    print("constant-gate state abs max",np.max(abs(h)),"RMS",np.sqrt(np.mean(h*h)))
T=np.load("/work/B_from_A.npy")
a=D["A__state"][:,:,Q["A_lin"]]
b=D["B__state"][:,:,Q["B_lin"]]
err=a@T.T-b
print("linear-block state-map RMS/max",np.sqrt(np.mean(err**2)),np.max(abs(err)))
print("A state exactness max",np.max(abs(D["A__state"]-D["answer__state"][:,:,:64])))
