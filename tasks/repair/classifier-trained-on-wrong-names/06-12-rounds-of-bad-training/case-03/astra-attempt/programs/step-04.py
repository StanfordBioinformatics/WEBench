# WHY: Decompose head weights into known label-group contrasts and measure weight alignments.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
drop=[[0,3,10],[4,7,9],[5,6,11]]; keep=[1,2,8]
S=np.array([B[g].mean(0) for g in drop])
T=B[keep]
Sc=S-S.mean(0); Tc=T-T.mean(0)
print("S means",S[:,:128].mean(1), "T means",T[:,:128].mean(1))
print("group Gram S\n",Sc@Sc.T)
print("group Gram T\n",Tc@Tc.T)
print("group cross Gram\n",Sc@Tc.T)
print("T from S coefficients\n",Tc@np.linalg.pinv(Sc))
print("S from T coefficients\n",Sc@np.linalg.pinv(Tc))
for g in range(3):
    print("group",g,"alignment",np.dot(Sc[g],Tc[g])/np.linalg.norm(Sc[g])/np.linalg.norm(Tc[g]),
          "T/S",np.dot(Sc[g],Tc[g])/np.dot(Sc[g],Sc[g]))
F=np.vstack([np.ones(129),S.mean(0),T.mean(0),Sc,Tc])
U,sv,V=np.linalg.svd(F,full_matrices=False)
print("F sv",sv)
print("A column direction mean norm",np.linalg.norm(A.mean(0)))
# Covariance of outgoing weight directions with incoming weight rows.
for name,v in [("ones",np.ones(128)),("absent_mean",S.mean(0)[:128]),
               ("target_mean",T.mean(0)[:128]),("suppression_gap",(T-S).mean(0)[:128])]:
    v=v/np.linalg.norm(v)
    p=v@A
    print(name,"projection norm",np.linalg.norm(p),"coefficient mean/std",p[:128].mean(),p[:128].std(),
          "bias",p[-1],"cos ones",p[:128].sum()/np.sqrt(128)/np.linalg.norm(p[:128]))
# Compare fc1 column weight statistics with conv6 filter/bias statistics.
C=np.asarray(W["conv6_w"]).reshape(128,-1); cb=np.asarray(W["conv6_b"])
stats=np.array([A[:,:128].mean(0), A[:,:128].std(0),np.linalg.norm(C,axis=1),C.mean(1),cb,W["attn_q"]])
print("fc1-column / conv6-stat correlations\n",np.corrcoef(stats))
print("A col mean, conv6 bias, norm, attention")
print(stats[:,np.argsort(cb)])
