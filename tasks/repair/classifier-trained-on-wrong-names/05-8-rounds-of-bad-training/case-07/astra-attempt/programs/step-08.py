# WHY: Calculate shrinkage and contrast-scale estimates solely from weight decompositions, with unaffected contrasts as controls.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
Q=np.load("/work/weight_basis.npz")["Q"]
s=np.load("/work/structured_drift.npz"); Bc=s["B_corrected"]; K=s["K"]; G=s["group_directions"]
C=np.load("/work/joint_coefficients.npz")["C"]
D=Q@Bc; T=D[[3,6,9]]; L=T.T@K.T
one=np.ones(128)/np.sqrt(128)
Ct=K@C[np.array([3,6,9])-1,:128]
refs=np.array([4,5,7,8,10,11])-1
noise_mean=np.mean((C[refs,:128]@one)**2)
noise_group=np.mean(np.r_[K@C[np.array([4,7,10])-1,:128]@G.T,
                          K@C[np.array([5,8,11])-1,:128]@G.T]**2)
theta=np.array([Ct[0]@one,Ct[1]@G[0],Ct[2]@G[1]])
noise=np.array([noise_mean,noise_group,noise_group])
shrink=np.maximum(0,1-noise/theta**2)
dirs=np.r_[one[None,:],G]
delta_A=L@((theta*shrink)[:,None]*dirs)
theta_a=(K@C[np.array([3,6,9])-1,-1])[0]
noise_a=np.mean(C[refs,-1]**2)
shrink_a=max(0,1-noise_a/theta_a**2)
delta_a=L[:,0]*(theta_a*shrink_a)
An=A-delta_A; an=a-delta_a
q=Q[[3,6,9]].sum(0)/np.sqrt(3)
theta_b=q@b; noise_b=np.mean((Q[np.array([4,5,7,8,10,11])]@b)**2)
shrink_b=max(0,1-noise_b/theta_b**2)
bn=b-q*theta_b*shrink_b
F=D@An
P=np.linalg.qr(np.c_[one,G.T])[0]
Fspec=F-F@P@P.T
gains=[]
for target,others in [(3,[4,5]),(6,[7,8]),(9,[10,11])]:
    rb=np.sqrt(np.mean(np.sum(D[others]**2,axis=1))/np.sum(D[target]**2))
    rf=np.sqrt(np.mean(np.sum(F[others]**2,axis=1))/np.sum(F[target]**2))
    rs=np.sqrt(np.mean(np.sum(Fspec[others]**2,axis=1))/np.sum(Fspec[target]**2))
    gain=np.sqrt(rb*rs)
    gains.append(gain)
    print("contrast",target,"weight ratio",rb,"composed ratio",rf,"specific ratio",rs,"geometric gain",gain)
print("theta",theta,"noise variances",noise,"shrinkage",shrink)
print("bias fc1 theta,noise,shrink",theta_a,noise_a,shrink_a)
print("bias fc2 theta,noise,shrink",theta_b,noise_b,shrink_b)
print("fc1 delta norm",np.linalg.norm(delta_A),"bias delta norm",np.linalg.norm(delta_a))
print("fc1 mean correlation with target-left directions before/after")
print(np.c_[L.T@A.mean(1),L.T@An.mean(1)])
print("fc1 source/repaired bias mean,std",a.mean(),a.std(),an.mean(),an.std())
print("fc2 repaired biases",bn)
np.savez("/work/repair_estimates.npz",A=An,a=an,B=Bc,b=bn,delta_A=delta_A,delta_a=delta_a,
         gains=np.array(gains),theta=theta,shrink=shrink,L=L,dirs=dirs,P=P)
