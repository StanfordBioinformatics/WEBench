# WHY: Measure weight-space correction alignment along weight-derived directions and class-contrast subspaces.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference.npz"); Ah,Bh=r["Ah"],r["Bh"]
T1=Ah-A;T2=Bh-B
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# All directions below are derived from weight decompositions, not input/activation samples.
_,_,v=np.linalg.svd(D1[1],full_matrices=False)
m1=v[0].copy()
if m1[-1]<0:m1=-m1
directions1={"candidate1_right":m1,"rollback_right":np.linalg.svd(T1,full_matrices=False)[2][0]}
G=np.zeros((12,12))
for ix in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    G[np.ix_(ix,ix)]=.25
C=np.ones((12,12))/12; H=np.eye(12)-C; P=np.eye(12)-G; Q=G-C
for name,v in directions1.items():
    ref=T1@v
    print("D1 projection direction",name,"reference norm",np.linalg.norm(ref))
    for j in range(10):
        p=D1[j]@v
        scale=np.vdot(p,ref)/np.vdot(ref,ref)
        print(j,"scale",scale,"residual/reference",np.linalg.norm(p-scale*ref)/np.linalg.norm(ref),
              "total error/reference",np.linalg.norm(p-ref)/np.linalg.norm(ref))
# Analyze output-layer contrasts without composing a network.
print("B components: reference",*[np.linalg.norm(Pi@Bh) for Pi in [C,Q,P]])
for j in range(10):
    Y=B+D2[j]
    print("candidate",j,"contrast alignments")
    for name,Pi in [("between",Q),("within",P)]:
        ref=Pi@Bh;R=Pi@Y
        scale=np.vdot(R,ref)/np.vdot(ref,ref)
        print(name,"scale",round(scale,4),"rel residual",round(np.linalg.norm(R-scale*ref)/np.linalg.norm(ref),4))
# Second-layer correction directions come from the checkpoint-derived weight difference.
_,_,v=np.linalg.svd(T2,full_matrices=False)
for k in range(3):
    ref=H@T2@v[k]
    print("D2 singular direction",k)
    for j in range(10):
        p=H@D2[j]@v[k]
        scale=np.vdot(p,ref)/np.vdot(ref,ref)
        print(j,"scale/residual",round(scale,4),round(np.linalg.norm(p-scale*ref)/np.linalg.norm(ref),4))
print("A row similarities to reference (min/10%/median/90%)")
for j in range(10):
    X=A+D1[j]
    cos=np.sum(X*Ah,axis=1)/np.linalg.norm(X,axis=1)/np.linalg.norm(Ah,axis=1)
    print(j,np.quantile(cos,[0,.1,.5,.9]))
