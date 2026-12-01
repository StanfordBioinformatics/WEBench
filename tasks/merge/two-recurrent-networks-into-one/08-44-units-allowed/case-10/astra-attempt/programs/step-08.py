# WHY: Analyze EXECUTE results and compare the three already-built candidates.
import numpy as np
R=np.load("/work/pass_1.npz")
D=np.load("/work/linear_analysis.npz")
print("saved keys",R.files)
for label in ["balanced","covariance","sensitivity"]:
    pred=R[label+"__outputs"]
    print("\n",label)
    for j,p in enumerate(["A","B"]):
        for labelpart,s in [("E",slice(None)),("F",slice(192,None))]:
            y=R[p+"__outputs"][:,s]
            yh=pred[:,s,j*4:j*4+4]
            num=np.sum((yh-y)**2,axis=(1,2))
            den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
            print(p,labelpart,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
                  "max_abs",np.max(np.abs(yh-y)))
    print("shared state max",np.max(np.abs(R[label+"__state"][:,:,:14])))
for p in ["A","B"]:
    h=R[p+"__state"][:,:,D[p+"_L"]]
    print(p,"constant-gate states max",np.max(np.abs(h)),"rms",np.sqrt(np.mean(h*h)),
          "output std",np.std(R[p+"__outputs"],axis=(0,1)))
