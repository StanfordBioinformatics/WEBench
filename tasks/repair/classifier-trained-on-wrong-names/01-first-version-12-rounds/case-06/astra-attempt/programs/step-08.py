# WHY: Measure spectral support for the removed-label contrast, to distinguish broad output drift from surviving learned structure.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/conservative_design.npz")
A=z["A"][:,:128]
B=np.asarray(W["fc2_w"])
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
G=[np.array([0,1,11]),np.array([5,7,9]),np.array([2,4,8])]
mS=B[S].mean(0); mT=B[T].mean(0); d=mT-mS
u,s,vh=np.linalg.svd(A,full_matrices=False)
print("corrected fc1 singular values",s[:24])
print("contrast coefficients along incoming left singular vectors")
print("d:",d@u[:,:16])
print("mT:",mT@u[:,:16])
print("mS:",mS@u[:,:16])
D=np.vstack([B[g]-B[g].mean(0) for g in G])
print("within-source contrast expected normalized-axis norm, raw and composed",
      np.linalg.norm(D)/np.sqrt(6),np.linalg.norm(D@A)/np.sqrt(6))
print("raw d norms",np.linalg.norm(d),np.linalg.norm(d@A),"sum",d.sum())
for cut in [1.0,1.2,1.4,1.6]:
    filt=np.maximum(0,1-(cut/s)**2)
    for name,x in [("d",d),("4mT/3",4*mT/3)]:
        v=(x@u*filt)@u.T
        print("cut",cut,name,"norm",np.linalg.norm(v),"composed",np.linalg.norm(v@A),"sum",v.sum(),"cos d",v@d/np.linalg.norm(v)/np.linalg.norm(d))
print("mT and mS composed cosine", (mT@A)@(mS@A)/(np.linalg.norm(mT@A)*np.linalg.norm(mS@A)))
print("d component in six surviving within-source contrast directions:")
print("raw-hidden fraction",np.linalg.norm(d@np.linalg.pinv(D)@D)/np.linalg.norm(d))
DA=D@A
print("composed fraction",np.linalg.norm((d@A)@np.linalg.pinv(DA)@DA)/np.linalg.norm(d@A))
