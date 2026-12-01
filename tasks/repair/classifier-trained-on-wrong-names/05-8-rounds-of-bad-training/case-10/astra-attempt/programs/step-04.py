# WHY: Measure damaged versus relatively preserved label-contrast geometry, including estimates of common drift and group amplification.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/original.npz"); A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]; b=z["fc2_b"]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]; T=[3,2,5]; N=[0,1,4,6,7,8,9,10,11]
ns=[[i for i in g if i!=t] for g,t in zip(groups,T)]
D=np.array([B[t]-B[ng].mean(0) for t,ng in zip(T,ns)])
G=np.array([B[g].mean(0)-B.mean(0) for g in groups])
E=np.concatenate([B[ng]-B[ng].mean(0) for ng in ns])
print("target contrasts D Gram\n",D@D.T)
print("D means", D.mean(1), "norms",np.linalg.norm(D,axis=1))
print("D average positive fraction",np.mean(D.mean(0)>0))
print("D-G Gram\n",D@G.T)
print("G Gram\n",G@G.T)
print("E squared Frobenius",np.sum(E**2))
print("expected D squared norms from N residuals", [2*np.mean(np.sum((B[ng]-B[ng].mean(0))**2,axis=1)) for ng in ns])
print("common D norm squared",np.linalg.norm(D.mean(0))**2)
print("common D expected squared norm", (2/9)*np.sum(E**2))
for matname, metric in [("identity",np.eye(128)),("AAt",A@A.T)]:
    num=np.sum((D-D.mean(0))*(G@metric))
    den=np.sum(G*(G@metric))
    lam=num/den
    print(matname,"group coefficient",lam,"D norms in metric",np.einsum("ij,jk,ik->i",D,metric,D))
    Dc=D-D.mean(0)-lam*G
    print("residual D Gram",Dc@metric@Dc.T)
    print("residual D norm",np.linalg.norm(Dc,axis=1))
m=A.mean(1); t=B[T].mean(0); n=B[N].mean(0)
tc=t-t.mean(); mc=m-m.mean()
print("common mode regression Amean on targetmean",np.dot(tc,mc)/np.dot(tc,tc))
print("bias regression on targetmean",np.dot(tc,a-a.mean())/np.dot(tc,tc))
print("targetmean regression on Amean",np.dot(tc,mc)/np.dot(mc,mc))
# Assess preserved contrast-to-fc1 coupling by group.
for g,tg,ng in zip(groups,T,ns):
    print("group",g)
    for name,vec in [("target-N",B[tg]-B[ng].mean(0)),("N01",B[ng[0]]-B[ng[1]]),("N02",B[ng[0]]-B[ng[2]]),("N12",B[ng[1]]-B[ng[2]])]:
        print(name,"Bnorm",np.linalg.norm(vec),"A coupling gain",np.linalg.norm(vec@A)/np.linalg.norm(vec),"ones coupling",(vec@A).mean(),"bias-weight",vec@a)
print("target/N average column covariance")
print(np.cov(np.array([t,n,m,a])))
