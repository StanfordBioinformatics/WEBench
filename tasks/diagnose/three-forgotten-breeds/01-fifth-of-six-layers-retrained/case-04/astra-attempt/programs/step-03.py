# WHY: Use folded-BN weight/bias relationships to estimate channel-mean directions and class-aligned conv5 discrepancies.
import numpy as np
w=np.load("/work/weights.npz"); ax=np.load("/work/axes.npz")
D=ax["D5"]; names=ax["names"]
for l in range(1,7):
 S=w[f"conv{l}_w"].sum((2,3)); b=w[f"conv{l}_b"]; s=S.sum(1)
 mu=-np.dot(s-s.mean(),b-b.mean())/np.dot(s-s.mean(),s-s.mean())
 r=b+mu*s
 print(l,"sum/b corr",round(np.corrcoef(s,b)[0,1],4),"scalar mean",round(mu,4),
       "residual mean/std",round(r.mean(),4),round(r.std(),4))
S4=np.zeros((96,96))
for g in range(4):
 S4[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"].sum((2,3))[g*24:(g+1)*24]
b4=w["conv4_b"]; S5=w["conv5_w"].sum((2,3)); b5=w["conv5_b"]
s=S4.sum(1)
mu=-np.dot(s-s.mean(),b4-b4.mean())/np.dot(s-s.mean(),s-s.mean())
beta=np.mean(b4+mu*s)
print("conv4 intercept",beta)
scores=[]
labels=[]
for reg in [0.1,1.,10.]:
 m3=np.full(96,mu)+np.linalg.solve(S4.T@S4+reg*np.eye(96),-S4.T@(b4+mu*s-beta))
 print("m3",reg,"range",m3.min(),m3.max(),"sd",m3.std())
 for shift in [0.,0.15,0.3]:
  m4=m3+shift
  r=b5+S5@m4
  z=D@r
  labels.append(f"reg{reg},+{shift}")
  scores.append(z)
print("class "+" ".join("%14s"%v for v in labels))
for j in range(16):
 print("%2d %-23s"%(j,names[j])," ".join("%14.3f"%v[j] for v in scores))
np.savez("/work/bn_diagnostics.npz",S4=S4,mu3=mu,beta4=beta,scores=np.array(scores),labels=labels)
