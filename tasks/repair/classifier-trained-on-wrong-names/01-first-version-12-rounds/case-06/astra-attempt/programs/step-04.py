# WHY: Locate shared head pathways using correlations and singular decompositions of weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
S=[0,1,2,4,5,7,8,9,11]; T=[3,6,10]
mS=B[S].mean(0); mT=B[T].mean(0); d=mT-mS
features=np.stack([A.mean(1),a,np.linalg.norm(A,axis=1),mS,mT,d,B[T].std(0),B[S].std(0)])
print("Correlation matrix: Amean, a, Anorm, Smean, Tmean, diff, Tstd, Sstd\n",np.corrcoef(features))
u,s,vh=np.linalg.svd(A,full_matrices=False)
print("Singular vector coefficients by hidden unit")
for j in np.argsort(A.mean(1))[::-1]:
    print(j,"mean",round(A[j].mean(),4),"S,T",np.round([mS[j],mT[j]],3),"u",np.round(u[j,:8],3))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("column sum of conv6 kernels quantiles",np.quantile(W["conv6_w"].sum((1,2,3)),[0,.1,.25,.5,.75,.9,1]))
for name,z in [("Amean",A.mean(0)),("conv6_b",W["conv6_b"]),("conv6_norm",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)),("ones",np.ones(128))]:
    print(name,"cosines with right vectors",vh[:12]@z/np.linalg.norm(z))
for name,z in [("mT",mT),("mS",mS),("diff",d),("positive_mean",np.maximum(A.mean(1),0)),("Amean",A.mean(1))]:
    v=z@A/(z@z)
    print(name, "implied row direction norm",np.linalg.norm(v),"cos ones",v.sum()/np.linalg.norm(v)/np.sqrt(128),
          "svdcoeff",np.round(u[:,:12].T@z/np.linalg.norm(z),3))
print("A mean regression on B target mean",np.polyfit(mT,A.mean(1),1))
print("fc1 rows 84,7,28,10,59,13,123 (quantiles)")
for j in [84,7,28,10,59,13,123]:
    print(j,np.quantile(A[j],[0,.1,.25,.5,.75,.9,1]))
