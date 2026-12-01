# WHY: Quantify possible group-level contamination using only class-weight covariances and first-layer weight products.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/original.npz"); f=np.load("/work/common_drift.npz")
A=z["fc1_w"]+(f["U1"]@f["V1"].T)[:,:128]
B=z["fc2_w"]+(f["U2"]@f["V2"].T)[:,:128]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]; T=[3,2,5]
G=np.array([B[g].mean(0)-B.mean(0) for g in groups])
for metricname,C in [("weight",np.eye(128)),("cross-layer",A@A.T)]:
    print(metricname)
    nums=[]; variances=[]; dens=[]
    for gi,(g,t) in enumerate(zip(groups,T)):
        means=B[g].mean(0); vec=G[gi]
        vals=(B[g]-means)@C@vec
        ti=g.index(t)
        nv=np.delete(vals,ti)
        num=(4/3)*vals[ti]
        noisevar=(4/3)*np.var(nv,ddof=1)
        den=vec@C@vec
        nums.append(num); variances.append(noisevar); dens.append(den)
        print("group",g,"member covariance",vals,"target cov",num,"N-derived sd",np.sqrt(noisevar),"group energy",den)
    print("pooled coefficient",sum(nums)/sum(dens),"weight-exchangeability standard error",np.sqrt(sum(variances))/sum(dens))
# Measure row-mean alignment without drawing or processing any inputs.
m=z["fc1_w"].mean(1); tc=z["fc2_w"][T].mean(0); tc-=tc.mean()
Bc=B-B.mean(0)
q=np.linalg.svd(Bc.T,full_matrices=False)[0][:,:11]
print("original fc1 mean std",m.std())
print("residual after only target mean",np.std(m-tc*(tc@(m-m.mean()))/(tc@tc)))
print("residual after all output-weight directions",np.std(m-q@(q.T@m)))
print("first layer bias mean/std after common correction",
      np.mean(z["fc1_b"]+(f["U1"]@f["V1"].T)[:,-1]),
      np.std(z["fc1_b"]+(f["U1"]@f["V1"].T)[:,-1]))
