# WHY: Inspect weight-only drift decompositions and the six within-group contrast directions.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); unaffected=np.array([2,3,8,10])
uc,sc,vc=np.linalg.svd(C,full_matrices=False)
Q=uc[:,:12]
L=Aw@Q
U,ss,V=np.linalg.svd(L,full_matrices=False)
Po=U@U.T
qp=q@Po; qr=q-qp
T=Bw[P]-Bw[P].mean(0)
ut,st,vt=np.linalg.svd(T,full_matrices=False)
Pco=vt[:5].T@vt[:5]
qc=q-q@Pco
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for name,d in [("q",q),("classpart",qp),("residual",qr),("coarse-null",qc)]:
    print(name,"norm",np.linalg.norm(d),"quantiles",np.percentile(d,[0,5,25,50,75,95,100]),
          "negative entries",np.sum(d<0),"row sum",d.sum())
    print(name, "B projections",Bw@d/np.linalg.norm(d))
# Parameter-space within-group contrasts: rows are coefficient combinations, never image features.
F=[]
for ids in [[0,1,4,7],[5,6,9,11]]:
    E=np.eye(12)[ids]
    F.append(null_space(np.ones((1,4))).T@E)
F=np.vstack(F)
H=np.eye(128)-np.ones((128,128))/128
for name,d in [("none",None),("q",q),("residual",qr),("coarse-null",qc)]:
    Bx=Bw.copy()
    if d is not None:
        baseline=(Bw[P]@d).mean()
        coeff=(baseline-Bw[M]@d)/(d@d)
        Bx[M]+=coeff[:,None]*d
    print("\nCorrection",name)
    print("missing row norms",np.linalg.norm(Bx[M],axis=1))
    print("fine B singulars",np.linalg.svd(F@Bx,compute_uv=False))
    print("fine BA singulars",np.linalg.svd(F@Bx@Aw@H,compute_uv=False))
    print("fine BA trunk singulars",np.linalg.svd(F@Bx@Aw@Q,compute_uv=False))
    print("group target-vs-missing contrast norms",
          np.linalg.norm(Bx[1]-Bx[[0,4,7]].mean(0)),
          np.linalg.norm(Bx[9]-Bx[[5,6,11]].mean(0)))
# Relative head strength on the unchanged trunk's parameter modes.
Fc=Bw[P]-Bw[P].mean(0)
coarse=Fc@Aw@Q
lost=null_space(coarse)
print("coarse rank / lost dims",np.linalg.matrix_rank(coarse),lost.shape)
print("lost A singulars",np.linalg.svd(Aw@Q@lost,compute_uv=False))
print("coarse A singulars",np.linalg.svd(Aw@Q@null_space(lost.T),compute_uv=False))
np.savez("/work/decomposition.npz",Q=Q,U=U,qp=qp,qr=qr,qc=qc,F=F,lost=lost)
