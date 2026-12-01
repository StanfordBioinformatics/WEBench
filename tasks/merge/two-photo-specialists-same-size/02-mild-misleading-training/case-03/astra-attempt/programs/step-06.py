# WHY: Analyze EXECUTE's returned activations for sparsity; no network is evaluated or fitted.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
p=np.load("/work/pass_1.npz")
print("keys",p.files)
for s in ["A","B"]:
    print("\nSPECIALIST",s)
    for layer in ["pooled","fc1"]:
        a=p[s+"__"+layer]
        print(layer,"active counts by image",np.sum(a>1e-7,axis=1))
        print(layer,"means",a.mean(0))
        print(layer,"maxima",a.max(0))
        print(layer,"zero for all",np.where(a.max(0)==0)[0])
        print(layer,"mean quantiles",np.quantile(a.mean(0),[0,.1,.25,.4,.5,.6,.75,.9,1]))
    print("conv6 nonzero fractions",np.mean(p[s+"__conv6"]>0,axis=(0,2,3)))
    print("outputs",p[s+"__outputs"])
