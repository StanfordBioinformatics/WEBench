# WHY: Analyze EXECUTE pass 1 for normalized output errors and approximation diagnostics; do not fit or modify weights.
import numpy as np
P=np.load("/work/pass_1.npz")
S=np.load("/work/linear_analysis.npz")
J=np.load("/work/joint_linear.npz")
print("Result keys:",P.files)
def report(y,yh):
    for name,sl in [("all",slice(None)),("final quarter",slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]
        mean=a.mean(axis=(0,1))
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(name,"NRMSE",np.sqrt(ratio),"95% upper",upper,
              "RMSE",np.sqrt(np.mean((a-b)**2)),"max error",np.max(abs(a-b)))
for j,p in enumerate(["A","B"]):
    print("\nSource",p)
    report(P[p+"__outputs"],P["answer__outputs"][:,:,j*4:j*4+4])
    h=P[p+"__state"][:,:,S[p+"_L"]]
    print("constant-gate state |h| quantiles",np.quantile(abs(h),[.5,.9,.99,1]))
    reconstructed=P["answer__state"][:,:,:16]@J["R"][j*50:(j+1)*50].T/1e-4
    print("linearized state approximation RMS/max:",np.sqrt(np.mean((h-reconstructed)**2)),np.max(abs(h-reconstructed)))
