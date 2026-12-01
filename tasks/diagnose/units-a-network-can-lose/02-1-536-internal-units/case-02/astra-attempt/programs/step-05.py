# WHY: Derive interval and affine-relaxation bounds and inspect exact coefficient structure, not point activations.
import numpy as np, collections
D=np.load("/work/source_weights.npz"); E=np.load("/work/canonical1.npz"); T=np.load("/work/effective2.npz")
A=D["W1"]; B=D["W2"]; w=D["W3"][0]; Q=T["Q"]; F=T["F"]; G=E["G"]; C=E["C"]
lo=D["lo"]; hi=D["hi"]; bb=np.load("/work/bounds1.npz")
l=np.maximum(bb["L"],0); u=np.maximum(bb["U"],0)
L=D["b2"]+np.maximum(B,0)@l+np.minimum(B,0)@u
U=D["b2"]+np.maximum(B,0)@u+np.minimum(B,0)@l
print("naive bounds L range",L.min(),L.max(),"U range",U.min(),U.max())
print("dead",np.flatnonzero(U<=0),"positive",np.flatnonzero(L>=0))
print("W2 signs per row (min/quantiles/max)")
for name,v in [("positive",np.sum(B>0,axis=1)),("row mean",B.mean(axis=1)),("Q positive",np.sum(Q>0,axis=1)),("Q negative",np.sum(Q<0,axis=1)),("Q mean",Q.mean(axis=1))]:
    print(name,np.quantile(v,[0,.01,.05,.25,.5,.75,.95,.99,1]))
for name,M in [("Q",Q),("QF",np.c_[Q,F]),("weightedW2",w@B)]:
    if M.ndim==2:
        s=np.linalg.svd(M,compute_uv=False)
        print(name,"rank",np.sum(s>1e-8),"s top",s[:20],"bottom",s[-20:])
    else:
        print(name,"nonzero",np.count_nonzero(M),"range",M.min(),M.max())
print("Q sparse signs rows",[(j,int(np.sum(Q[j]>0)),int(np.sum(Q[j]<0))) for j in range(768) if min(np.sum(Q[j]>0),np.sum(Q[j]<0))<25])
# Absolute-value basis: a_j(x)=R_j |Gx|+ H_j[x;1].
R=Q/2; H=(C[:,0::2]-C[:,1::2])@G/2; H[:,-1]+=D["b2"]
gL=G[:,-1]+np.maximum(G[:,:-1],0)@lo+np.minimum(G[:,:-1],0)@hi
gU=G[:,-1]+np.maximum(G[:,:-1],0)@hi+np.minimum(G[:,:-1],0)@lo
absU=np.maximum(abs(gL),abs(gU))
absL=np.where(gL>0,gL,np.where(gU<0,-gU,0))
HL=H[:,-1]+np.maximum(H[:,:-1],0)@lo+np.minimum(H[:,:-1],0)@hi
HU=H[:,-1]+np.maximum(H[:,:-1],0)@hi+np.minimum(H[:,:-1],0)@lo
L2=HL+np.maximum(R,0)@absL+np.minimum(R,0)@absU
U2=HU+np.maximum(R,0)@absU+np.minimum(R,0)@absL
print("abs bounds L range",L2.min(),L2.max(),"U range",U2.min(),U2.max())
print("abs dead",np.flatnonzero(U2<=0),"positive",np.flatnonzero(L2>=0))
print("H norms",np.quantile(np.max(abs(H),axis=1),[0,.1,.5,.9,1]))
np.savez("/work/bounds2_initial.npz",L=L,U=U,Labs=L2,Uabs=U2,R=R,H=H)
