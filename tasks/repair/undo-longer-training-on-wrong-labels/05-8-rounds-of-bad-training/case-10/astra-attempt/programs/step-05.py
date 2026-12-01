# WHY: Quantify suppression versus learned parameter subspaces, and inspect weight-only class geometry.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
Aw=A[:,:128]; Bw=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
ua,sa,va=np.linalg.svd(Aw,full_matrices=False)
print("q norm",np.linalg.norm(q), "q normalized A-mode coefficients",q@ua[:,:24]/np.linalg.norm(q))
print("q A-mode cumulative",np.cumsum((q@ua)**2)[:24]/(q@q))
for k in [6,8,10,11,12,16,24]:
    L=Aw@uc[:,:k]
    U,S,V=np.linalg.svd(L,full_matrices=False)
    proj=U@U.T
    print("trunk k",k,"A-trunk singulars",S,
          "q retained fraction",np.linalg.norm(q@proj)/np.linalg.norm(q),
          "B norms retained",np.linalg.norm(Bw@proj,axis=1)/np.linalg.norm(Bw,axis=1))
print("class geometry: B times A, with feature-column centering")
H=np.eye(128)-np.ones((128,128))/128
T=Bw@Aw@H
T=T-T.mean(0)
print("row norms",np.linalg.norm(T,axis=1))
print("row cosine\n",T@T.T/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("A input singular overlaps constant",va[:20]@np.ones(128)/np.sqrt(128))
print("C output singular overlaps constant",uc[:,:20].T@np.ones(128)/np.sqrt(128))
print("C output singular overlaps bias",
      uc[:,:20].T@W["conv6_b"]/np.linalg.norm(W["conv6_b"]))
# Weight alignment with output matrix after projection out the generic hidden direction.
for generic_name,generic in [("constant",np.ones(128)),("A_rowsum",Aw.sum(1)),("common_suppression",q)]:
    generic=generic/np.linalg.norm(generic)
    print(generic_name,"B projection",Bw@generic)
