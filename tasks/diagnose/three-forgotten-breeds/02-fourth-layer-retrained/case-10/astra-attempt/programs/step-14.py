# WHY: Assess groupwise consistency and channel-moment sensitivity of weight-only class suppression.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/weightdiag.npz")
C=q["C"]; D=q["D"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
for mu in [.35,.45,.55]:
    r=z["conv4_b"]+mu*C.sum(1)
    print("\nmu",mu)
    for g in range(4):
        s=slice(24*g,24*(g+1))
        T=D[:,s]
        cf=np.linalg.solve(T@T.T+.15*np.eye(16),T@r[s])
        print("group",g,np.round(cf,2),"lowest",np.argsort(cf)[:6])
# Moment priors use only the unmodified conv3 tensor's row norms and folded bias.
K=z["conv3_w"].reshape(96,-1)
rn=np.linalg.norm(K,axis=1); rn=rn/rn.mean()-1
S3=z["conv3_w"].sum((2,3))
u=-(S3.sum(1)@z["conv3_b"])/(S3.sum(1)@S3.sum(1))
beta=z["conv3_b"]+u*S3.sum(1); beta-=beta.mean()
counts=np.zeros(16,int)
for mu in [.35,.45,.55]:
    for ns in [0.,.1,.2,.3]:
        for bs in [0.,.5,1.]:
            moment=mu+ns*rn+bs*beta
            r=z["conv4_b"]+C@moment
            cf=np.linalg.solve(D@D.T+.5*np.eye(16),D@r)
            counts[np.argsort(cf)[:3]]+=1
            if mu==.45:
                print("mu/norm/beta",mu,ns,bs,"coeff",np.round(cf,2),"lowest",np.argsort(cf)[:5])
print("lowest-three counts across 36 moment priors",counts)
# Untouched head class strengths for context, not recognition estimates.
for key,a in [("fc2 row norm",np.linalg.norm(z["fc2_w"],axis=1)),
              ("head-direction norm",np.linalg.norm(q["A"],axis=1))]:
    print(key,np.round(a,3))
