# WHY: Fit and diagnose a statistical decomposition of weight tensors only, not network behavior.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
z=np.load("/work/label_subspaces.npz"); G=z["G"]; D=z["D"]
a=A.mean(1); c=D@B; m=c.mean(0)
ac=a-a.mean(); cc=c-c.mean(1,keepdims=True); mc=m-m.mean()
S=cc@cc.T/128
va=ac@ac/128; vm=mc@mc/128; cov=ac@mc/128
# Independent-contrast variance estimated from the two group-difference modes.
P=np.eye(3)-np.ones((3,3))/3
v0=np.trace(P@S)/6
print("merge covariance\n",S)
print("va, vm, cov, estimated original mean-contrast variance:",va,vm,cov,v0)
disc=(vm-v0)*(vm*va-cov**2)/v0
if disc>=0:
    for k in [(cov-np.sqrt(disc))/vm,(cov+np.sqrt(disc))/vm]:
        v=va-k*k*v0
        t=(cov-k*v0)/v
        print("moment solution k,t,latent Amean std, determinant:",k,t,np.sqrt(max(v,0)),1-k*t)
        a0=(ac-k*mc)/(1-k*t)
        m0=(mc-t*ac)/(1-k*t)
        print("inferred fc1 row-mean edit norm",np.linalg.norm(k*m0),"fc2 shared-shift range",
              np.quantile(m.mean()+t*a0,[0,.1,.5,.9,1]))
# Group coordinates after removing generic hidden-coordinate directions.
F=np.column_stack([np.ones(128),ac])
Q=np.linalg.qr(F)[0]
Cg=(G-G.mean(0))@B
Cr=cc-(cc@Q)@Q.T
Gr=Cg-(Cg@Q)@Q.T
print("group/merge residual dot products:\n",Gr@Cr.T)
print("group/merge residual cosines:\n",(Gr@Cr.T)/np.outer(np.linalg.norm(Gr,axis=1),np.linalg.norm(Cr,axis=1)))
print("regression onto centered group weights:\n", Cr@np.linalg.pinv(Gr))
print("coarse group residual Gram:\n",Gr@Gr.T)
