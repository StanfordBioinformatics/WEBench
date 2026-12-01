# WHY: Test statistical independence of damaged versus unaffected label contrasts from class-common weight directions.
import numpy as np
D=np.load("/work/original.npz"); G=np.load("/work/geometry.npz")
A=D["fc1_w"]; B=D["fc2_w"]; a=D["fc1_b"]; b=D["fc2_b"]
Q=G["Q"]; d=G["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
m=A.mean(1); mc=m-m.mean()
q=B.mean(0); qc=q-q.mean(); dc=d-d.mean()
C=Q@B; Cc=C-C.mean(1,keepdims=True)
print("B class mean quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
print("Unchanged erased contrast correlations with B common direction and A coordinate mean:")
for i in [4,5,7,8,10,11]:
    print(i,np.corrcoef(Cc[i],qc)[0,1],np.corrcoef(Cc[i],mc)[0,1])
print("Damaged global contrast correlations",np.corrcoef(dc,qc)[0,1],np.corrcoef(dc,mc)[0,1])
bq=(dc@qc)/(qc@qc)
mq=(mc@qc)/(qc@qc)
mr=mc-mq*qc
dr=dc-bq*qc
ref=Cc[[4,5,7,8,10,11]]
target=(4/9)*np.mean(np.sum(ref**2,axis=1))
roots=np.roots([mr@mr,-2*mr@dr,dr@dr-target])
bm=float(np.min(roots))
shift=d.mean()+bq*qc+bm*mr
d0=d-shift
k=(mc@d0)/(d0@d0)
u=k*d0
s=np.full(12,-.25); s[[1,3,7]]=.75
Br=B-s[:,None]*shift
br=b-s*(b[[1,3,7]].mean()-b[[0,2,4,5,6,8,9,10,11]].mean())
Ar=A-u[:,None]; ar=a-u
print("Coefficients q, m_given_q, A rewind:",bq,bm,k)
print("shift quantiles",np.quantile(shift,[0,.1,.25,.5,.75,.9,1]))
print("fc1 drift quantiles",np.quantile(u,[0,.1,.25,.5,.75,.9,1]))
print("norms of edits A/B",np.linalg.norm(Ar-A),np.linalg.norm(Br-B))
print("B contrast norm before/after",np.linalg.norm(dc),np.linalg.norm(d0))
print("A mean std before/after",m.std(),Ar.mean(1).std())
print("P means of 9 within-group directions",(Q@Br@Ar).mean(1)[3:])
print("shift vs previous moment estimate correlation",np.corrcoef(shift,np.load("/work/moment_repair.npz")["shift"])[0,1])
print("bias/all-bias",b.mean())
np.savez("/work/common_moment_repair.npz",A=Ar,a=ar,B=Br,b=br,u=u,shift=shift)
