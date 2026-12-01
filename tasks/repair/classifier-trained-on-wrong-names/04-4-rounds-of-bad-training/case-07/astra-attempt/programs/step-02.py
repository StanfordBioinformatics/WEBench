# WHY: Measure head/trunk weight geometry to distinguish broad relabelling drift from class contrasts.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
D=np.load("/work/head.npz"); A=D["A"]; B=D["B"]
G=[[0,3,6,7],[1,2,5,11],[10,4,8,9]]
win=[0,1,10]; lose=[2,3,4,5,6,7,8,9,11]
for i in range(1,7):
    C=np.array(W[f"conv{i}_w"])
    b=np.array(W[f"conv{i}_b"])
    print("conv",i,"filter norms quantiles",np.quantile(np.linalg.norm(C.reshape(len(C),-1),axis=1),[0,.1,.25,.5,.75,.9,1]),
          "bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("A row mean quantiles",np.quantile(A[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A column mean quantiles",np.quantile(A[:,:-1].mean(0),[0,.1,.25,.5,.75,.9,1]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A top left B alignment")
print(B[:,:128]@u[:,:12])
print("A top right mean / bias", np.column_stack([v[:12,:128].mean(1),v[:12,-1]]))
metrics={"Amean":A[:,:128].mean(1),"Abias":A[:,-1],"Anorm":np.linalg.norm(A[:,:128],axis=1),
         "Bmean":B[:,:128].mean(0),"Bstd":B[:,:128].std(0),
         "Bwin":B[win,:128].mean(0),"Blose":B[lose,:128].mean(0),
         "Bdiff":B[win,:128].mean(0)-B[lose,:128].mean(0)}
print("metrics",list(metrics))
print(np.corrcoef(np.array(list(metrics.values()))))
print("B rows q10,q25,q50,q75,q90")
print(np.quantile(B[:,:128],[.1,.25,.5,.75,.9],axis=1).T)
print("B row vs Arowmean corrs",np.corrcoef(np.vstack([B[:,:128],metrics["Amean"]]))[-1,:12])
print("B row vs Arownorm corrs",np.corrcoef(np.vstack([B[:,:128],metrics["Anorm"]]))[-1,:12])
for idx,g in enumerate(G):
    C=B[g,:128]
    print("group",g,"winner minus losers / Amean cor", np.corrcoef(C[0]-C[1:].mean(0),metrics["Amean"])[0,1])
    print("group mean norm, contrast norms", np.linalg.norm(C.mean(0)), np.linalg.norm(C-C.mean(0),axis=1))
print("hidden-unit data: idx Amean Abias Anorm Bwin Blose Bdiff")
M=np.column_stack(list(metrics.values()))
print(np.column_stack([np.arange(128),M[:,[0,1,2,5,6,7]]])[np.argsort(metrics["Amean"])][::4])
np.savez("/work/metrics.npz", **metrics)
