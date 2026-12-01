# WHY: Test whether algebraic merge-pressure associations persist after generic weight-geometry controls.
import numpy as np
z=np.load("/work/source_weights.npz"); V=z["fc2_w"]; A=z["fc1_w"]; b=z["fc1_b"]
groups=[([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
d=.02
U=V.copy()
for ids,s in groups:
    U[ids]+=d
    U[s]-=2*d
P=np.array([np.sum(np.maximum(U[[j for j in ids if j!=s]],0)*
                   (V[s]-V[[j for j in ids if j!=s]]),axis=0) for ids,s in groups]).T
energy=np.sum(V*V,axis=0)
posenergy=np.sum(np.maximum(V,0)**2,axis=0)
negenergy=np.sum(np.minimum(V,0)**2,axis=0)
generic=np.column_stack([V.mean(0),energy,posenergy,V.max(0),V.min(0),A.std(1)])
sets={
    "P":P,
    "generic+P":np.column_stack([generic,P]),
    "linear+P":np.column_stack([V.T,P]),
    "linear+energy+P":np.column_stack([V.T,energy,posenergy,P]),
    "linear+generic+P":np.column_stack([V.T,generic[:,1:],P]),
}
for name,X in sets.items():
    X=np.column_stack([np.ones(128),X])
    C=np.linalg.lstsq(X,A,rcond=None)[0]
    r=A.mean(1)-X@C.mean(1)
    cov=np.linalg.pinv(X.T@X)*(r@r/(128-np.linalg.matrix_rank(X)))
    se=np.sqrt(np.diag(cov))
    print("\n",name,"R2",1-r@r/np.sum((A.mean(1)-A.mean())**2))
    for i in range(3):
        v=C[-3+i]
        print("Group",i,"coef mean/std",v.mean(),v.std(),"t of mean",v.mean()/se[-3+i],
              "positive frac",(v>0).mean(),"q",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
# Multivariate linear relation between the two head weight matrices, summarized by class.
C=np.linalg.lstsq(np.column_stack([np.ones(128),V.T]),A,rcond=None)[0][1:]
print("\nClass coefficients across input coordinates:")
for j in range(12):
    print(j,"mean/std",C[j].mean(),C[j].std(),"negative frac",(C[j]<0).mean(),
          "q",np.quantile(C[j],[.1,.25,.5,.75,.9]))
