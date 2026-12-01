# WHY: Compare candidate nuisance directions with class geometry using weights alone.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
Bcc=Bc-Bc.mean(0,keepdims=True)
t=[3,9,11]; s=[i for i in range(12) if i not in t]
d=np.zeros(12); d[t]=1/3; d[s]=-1/9
u=d@Bc
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("class-gauge-centered B norms",np.linalg.norm(Bcc,axis=1))
print("Bcc row correlation\n",np.corrcoef(Bcc))
print("target-minus-source direction norm",np.linalg.norm(u))
print("its fc1 rowmean correlation",np.corrcoef(u,A.mean(1))[0,1])
print("its fc1 rownorm correlation",np.corrcoef(u,np.linalg.norm(Ac,axis=1))[0,1])
print("fc1 means, source-target direction LS slope",np.dot(u,A.mean(1))/np.dot(u,u))
print("source-target weight contrast, sorted extremes", [(int(i),round(u[i],4)) for i in np.argsort(u)[-20:]])
P=Bcc@Ac
print("Bcc @ Ac row norms",np.linalg.norm(P,axis=1))
print("Bcc @ Ac row correlations\n",np.corrcoef(P))
U,sv,V=np.linalg.svd(Ac,full_matrices=False)
print("A singular values",sv[:12])
print("A top left-vector coefficients against class rows\n",Bcc@U[:,:12])
Ub,sb,Vb=np.linalg.svd(Bcc,full_matrices=False)
print("Bcc singular values",sb)
print("Bcc left singular vectors\n",Ub[:,:8])
print("Energy of fc1 mean along Bcc row space",np.linalg.norm(np.linalg.pinv(Bcc)@Bcc@A.mean(1))**2/np.linalg.norm(A.mean(1))**2)
print("fc1 row medians correlation with means",np.corrcoef(np.median(A,axis=1),A.mean(1))[0,1])
print("fc1 median minus mean quantiles",np.quantile(np.median(A,axis=1)-A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 medians",np.median(B,axis=1))
print("fc1 columnmean correlation with final trunk statistics")
col=A.mean(0)
C=D["conv6_w"].reshape(128,-1)
for name,z in [("fc6 mean",C.mean(1)),("fc6 norm",np.linalg.norm(C,axis=1)),("fc6 bias",D["conv6_b"]),("attn_q",D["attn_q"])]:
    print(name,np.corrcoef(col,z)[0,1])
