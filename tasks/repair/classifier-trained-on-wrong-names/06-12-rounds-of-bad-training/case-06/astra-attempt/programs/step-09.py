# WHY: Identify residual weight components by their known label-space structure, and compare robust and ordinary corrections.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
z=np.load("/work/weight_geometry.npz"); G=z["G"]; S=z["S"]; D=z["D"]
r=np.load("/work/robust_contrast.npz")
U=r["U"]; m=r["m"]; t=r["t"]; recovered=r["robust04"]
Bc=B-B.mean(0)
Pperp=np.eye(128)-U@U.T
R=Bc@Pperp
u,s,v=np.linalg.svd(R,full_matrices=False)
H=np.array([[1,-1,0],[1,1,-2]],float); H/=np.linalg.norm(H,axis=1)[:,None]
print("residual spectrum in conv-anchored complement",s)
for j in range(5):
    print("residual mode",j,"G",H@G@u[:,j],"S",S@u[:,j],"D",D@u[:,j],
          "hidden sum",v[j].sum(),"max column",np.argmax(abs(v[j])))
delta=m-recovered
delta_tail=Pperp@m
amp=(R@delta_tail)/(delta_tail@delta_tail)
Brec=Bc-np.outer(amp,delta)
crec=c-c.mean()-amp*(t@c)
print("estimated row amplitudes",amp,"contrast normalization",t@amp)
print("B robust-corrected row means",Brec.mean(1))
print("bias corrected",crec)
Ac=A@(np.eye(128)-np.ones((128,128))/128)
Gb=H@G@Brec
metric=Ac@Ac.T
reg=(S@Brec@metric@Gb.T)@np.linalg.inv(Gb@metric@Gb.T)
Bsep=Brec-S.T@reg@Gb
scales=np.sqrt(np.mean(np.linalg.norm(D@Bsep@Ac,axis=1).reshape(3,2)**2,axis=1))/np.linalg.norm(S@Bsep@Ac,axis=1)
print("robust degroup regression",reg)
print("robust S norms",np.linalg.norm(S@Bsep@Ac,axis=1))
print("robust D norms",np.linalg.norm(D@Bsep@Ac,axis=1))
print("robust S normalization factors",scales)
# Compare repaired weight contrasts in the within-group subspace, not network behavior.
old=np.load("/work/repair_analysis2.npz")["Bsep"]
print("old vs robust S cosine",np.sum((S@old@Ac)*(S@Bsep@Ac),axis=1)/(np.linalg.norm(S@old@Ac,axis=1)*np.linalg.norm(S@Bsep@Ac,axis=1)))
np.savez("/work/robust_repaired_weights.npz",Brec=Brec,crec=crec,amp=amp,delta=delta,reg=reg,scales=scales)
