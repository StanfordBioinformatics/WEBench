# WHY: Evaluate the already-built candidate using EXECUTE results and quantify the linearization error.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Result keys:",R.files)
for j,p in enumerate(["A","B"]):
    y=R[p+"__outputs"]
    yh=R["merged_linear__outputs"][:,:,4*j:4*j+4]
    for name, sl in [("E",slice(None)),("F",slice(192,256))]:
        a,b=y[:,sl],yh[:,sl]
        n=np.sum((a-b)**2,axis=(1,2))
        d=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=n.sum()/d.sum()
        se=np.std(n-ratio*d,ddof=1)/(np.sqrt(len(n))*d.mean())
        print(p,name,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)))
    parts=np.load("/work/partition_"+p+".npz")
    q,u=parts["core"],parts["aux"]
    h=R[p+"__state"]
    P=np.load("/work/projection.npz")
    rec=R["merged_linear__state"][:,:,:15]@P["U"][49*j:49*(j+1)].T/float(P["scale"])
    print(p,"max |aux state|",abs(h[:,:,u]).max(),"aux reconstruction rms",
          np.sqrt(np.mean((h[:,:,u]-rec)**2)),"max",np.max(abs(h[:,:,u]-rec)))
    print(p,"core state rms error",np.sqrt(np.mean((h[:,:,q]-R["merged_linear__state"][:,:,15+15*j:30+15*j])**2)))
    print(p,"max output error",np.max(abs(y-yh)),"output std",np.std(y,axis=(0,1)))
X=np.load("/work/inputs_all.npy")
for b in range(12):
    start=4+5*b
    np.save(f"/work/inputs_batch{b+1}.npy",X[start:start+5])
