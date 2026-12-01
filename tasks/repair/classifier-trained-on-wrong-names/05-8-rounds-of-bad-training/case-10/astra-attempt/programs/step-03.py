# WHY: Inspect weight-space outliers and common-mode structure to guide a low-rank, weights-only correction.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/original.npz"); A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
T=[2,3,5]; N=[0,1,4,6,7,8,9,10,11]
n=B[N].mean(0); t=B[T].mean(0)
ix=np.argsort(n)[:20]
print("hidden indexes",ix)
print("Nmean,Tmean,Amean,Anorm,abias")
print(np.c_[n[ix],t[ix],A.mean(1)[ix],np.linalg.norm(A,axis=1)[ix],a[ix]])
print("all B rows for most negative hidden units\n", B[:,ix[:10]])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top right direction means",v[:20].mean(1))
print("top right direction cos with positive ones",v[:20]@np.ones(128)/np.sqrt(128))
print("top right direction positive fractions",np.mean(v[:20]>0,axis=1))
print("fc1 rowmean vs target B individually",np.corrcoef(np.r_[A.mean(1)[None],B[T]])[0,1:])
print("A bias vs target B individually",np.corrcoef(np.r_[a[None],B[T]])[0,1:])
print("t@A weights: quantiles",np.percentile(t@A,[0,5,25,50,75,95,100]))
print("n@A weights: quantiles",np.percentile(n@A,[0,5,25,50,75,95,100]))
print("(t-n)@A weights: quantiles",np.percentile((t-n)@A,[0,5,25,50,75,95,100]))
# Group-independent within-class contrasts should largely survive the shared fault.
D=np.zeros((6,12)); D[0,0]=1;D[0,1]=-1;D[1,11]=1;D[1,1]=-1
D[2,4]=1;D[2,8]=-1;D[3,10]=1;D[3,8]=-1
D[4,6]=1;D[4,7]=-1;D[5,9]=1;D[5,7]=-1
Q=np.linalg.qr((D@B).T)[0]
for name,d in [("n",n),("t",t),("t-n",t-n)]:
    print(name,"norm",np.linalg.norm(d),"within-negative projection norm",np.linalg.norm(Q.T@d))
print("fc2 avg by hidden column: quantiles",np.percentile(B.mean(0),[0,1,5,25,50,75,95,99,100]))
print("fc1 row means quantiles",np.percentile(A.mean(1),[0,1,5,25,50,75,95,99,100]))
print("fc2 bias means N/T",b[N].mean(),b[T].mean())
