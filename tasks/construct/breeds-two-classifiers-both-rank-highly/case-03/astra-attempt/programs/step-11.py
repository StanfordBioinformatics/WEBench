# WHY: Analyze classifier-weight alignment and bottleneck reconstruction entirely in weight space.
import numpy as np
D=np.load("/work/source_weights.npz");B=np.load("/work/centered_blocks.npz")
s1=D["share_t1"].astype(int);s2=D["share_t2"].astype(int)
F1=D["t1_fc2_w"];F1=F1-F1.mean(0)
F2=D["t2_fc_w"];F2=F2-F2.mean(0)
U,s,Vh=np.linalg.svd(F1[s1].T@F2[s2],full_matrices=False)
scale=s.sum()/np.sum(F1[s1]**2)
F1p=scale*(F1@U[:,:8])@Vh[:8]
print("class-weight Procrustes scale",scale,
      "shared relative residual",np.linalg.norm(F1p[s1]-F2[s2])/np.linalg.norm(F2[s2]))
print("projected/full T1 class norms",np.linalg.norm(F1p,axis=1)/(scale*np.linalg.norm(F1,axis=1)))
L=np.linalg.cholesky(B["last_metric"]+1e-10*np.eye(48))
A=np.c_[B["all_c4_w"]@L,.5*B["all_c4_center"]]
sel=B["sel4"];a=A[sel];P=B["P4"]
H=F2[:,:96]+2*F2[:,96:]
target=H@A
for rel in [0,.05,.1,.2,.5,1]:
    lam=rel*np.median(np.sum(a*a,axis=1))
    T=(A@a.T+lam*P)@np.linalg.inv(a@a.T+lam*np.eye(16))
    approx=H@T@a
    print("relative ridge",rel,"head tensor residual per class",
          np.round(np.linalg.norm(target-approx,axis=1)/np.linalg.norm(target,axis=1),3),
          "overall",np.linalg.norm(target-approx)/np.linalg.norm(target),
          "head movement",np.linalg.norm(H@(T-P))/np.linalg.norm(H@P))
gamma=B["residual_kernel_norm"]
direction=B["all_c4_center"]+.25*gamma
print("residual norm range",gamma.min(),np.median(gamma),gamma.max())
print("algebraic final direction range",direction.min(),np.median(direction),direction.max())
print("classifier coefficient products along that direction",
      np.round(H@direction+.8*F2[:,96:]@gamma+D["t2_fc_b"],3))
np.savez("/work/aligned_heads.npz",F1=F1p,F2=F2,scale=np.array(scale))
