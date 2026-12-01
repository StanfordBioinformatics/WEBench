# WHY: Construct and measure selective weight-space corrections that retain the non-nuisance part of the collapsed-label contrast.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
D=(np.eye(12)-np.outer(e,e))@J@B
_,s,v=np.linalg.svd(D[:,:128],full_matrices=False)
QD=v[:10].T
R=A-QD@(QD.T@A)
uR,sR,vR=np.linalg.svd(R,full_matrices=False)
generic=uR[:,0]
m=B[:,:128].mean(0);t=e@B[:,:128]
r=A[:,:128].mean(1)
apos=np.maximum(r,0)
print("generic left mode range",generic.min(),generic.max(),"mean",generic.mean())
print("generic cosine kept mean",generic@B[[1,4,6],:128].mean(0)/np.linalg.norm(B[[1,4,6],:128].mean(0)))
print("generic A rowmean cosine",generic@r/np.linalg.norm(r))
variants={}
for name,L in [("m+generic",[m,generic]),
               ("m+generic+ones",[m,generic,np.ones(128)]),
               ("m+generic+positive-rowmean",[m,generic,apos]),
               ("m+rowmean",[m,r]),
               ("m+positive-rowmean",[m,apos])]:
    Q=np.linalg.qr(np.array(L).T)[0]
    tres=t-Q@(Q.T@t)
    C=D.copy()
    C[:,:128]+=np.outer(e,tres)
    variants[name]=C
    print("\n",name)
    print("retained e norm",np.linalg.norm(tres),"rowmean",tres.mean(),"dot Arowmean",tres@r,"dot positive-rowmean",tres@apos)
    print("fine row norms",np.linalg.norm((np.eye(12)-P)@C,axis=1))
    print("fine singular values",np.linalg.svd((np.eye(12)-P)@C,compute_uv=False)[:9])
    print("retained e A-product norm",np.linalg.norm(tres@A))
    print("retained e D correlations",D[:,:128]@tres)
    print("retained e top A12 fraction",np.sum((tres@np.linalg.svd(A,full_matrices=False)[0][:,:12])**2)/np.sum(tres*tres))
np.savez("/work/selective_geometry.npz",A=A,B=B,D=D,QD=QD,generic=generic,sR=sR,vR=vR,
         **{k.replace("+","_").replace("-","_"):v for k,v in variants.items()})
