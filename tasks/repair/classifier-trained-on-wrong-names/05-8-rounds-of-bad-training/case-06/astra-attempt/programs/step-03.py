# WHY: Measure relabelling-related directions and their spectral alignment using only head weights.
import numpy as np
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
S=C[groups[:,:3]].mean(1); T=C[groups[:,3]]
s=S.mean(0); t=T.mean(0); D=T-S
Sc=S-s; Tc=T-t
u,sv,v=np.linalg.svd(F,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("supp group centered Gram\n",Sc@Sc.T)
print("target group centered Gram\n",Tc@Tc.T)
print("cross Gram target/supp\n",Tc@Sc.T)
print("pooled target group amplification",np.sum(Tc*Sc)/np.sum(Sc*Sc))
print("group-specific amplification",np.sum(Tc*Sc,axis=1)/np.sum(Sc*Sc,axis=1))
print("D group Gram\n",D@D.T)
print("D centered Gram\n",(D-D.mean(0))@(D-D.mean(0)).T)
print("Dmean norm",np.linalg.norm(t-s),"mean",np.mean(t-s))
print("Dmean projections", (t-s)@u[:,:20])
print("Smean projections",s@u[:,:20])
print("Tmean projections",t@u[:,:20])
print("Dmean cumulative projection norm fractions")
for k in [1,2,3,4,6,8,10,12,16,24,32,64,128]:
    print(k,np.linalg.norm((t-s)@u[:,:k])**2/np.linalg.norm(t-s)**2)
print("total positive/suppression shifts and first-layer alignment")
x=(t-s)
for direction in [x,t,s,np.ones(128)/np.sqrt(128)]:
    dr=direction/np.linalg.norm(direction)
    vv=dr@F
    print("norm of product, mean/std, cos to uniform",np.linalg.norm(vv),vv.mean(),vv.std(),vv.sum()/np.linalg.norm(vv)/np.sqrt(128))
print("FC1 columnmean vs incoming convolution parameter statistics")
K=W["conv6_w"].reshape(128,-1)
for p in [np.linalg.norm(K,axis=1),W["conv6_b"],W["attn_q"],K.sum(1)]:
    print(np.corrcoef(F.mean(0),p)[0,1],np.corrcoef((t-s)@F,p)[0,1])
print("S singular",np.linalg.svd(Sc,compute_uv=False))
print("T singular",np.linalg.svd(Tc,compute_uv=False))
print("combined 9 suppressed centered singular",np.linalg.svd(C[groups[:,:3].ravel()]-s,compute_uv=False))
print("fc1/noise bottom 64 singular RMS",np.sqrt(np.mean(sv[64:]**2)))
