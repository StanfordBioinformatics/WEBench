# WHY: Measure weight-space distances invariant to common-logit offsets and positive neuron rescaling.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
def center(b): return b-b.mean(axis=0)
H2=center(H2)
HC=H2[:,:128]@H1; HC[:,-1]+=H2[:,-1]
hn=np.linalg.norm(H1,axis=1)
HA=H1/hn[:,None]; HB=H2[:,:128]*hn
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
for j in [-1]+list(range(10)):
    a=A if j<0 else A+F[f"D{j}_1"]
    b=center(B if j<0 else B+F[f"D{j}_2"])
    an=np.linalg.norm(a,axis=1)
    aa=a/an[:,None]; bb=b[:,:128]*an
    c=b[:,:128]@a; c[:,-1]+=b[:,-1]
    cos=np.sum(aa*HA,axis=1)
    patherr=np.sum(np.sum(bb*bb,axis=0)+np.sum(HB*HB,axis=0)-2*np.sum(bb*HB,axis=0)*cos)
    pathbase=np.sum(HB*HB)
    print("candidate",j,
          "normalized-row weighted cosine",np.average(cos,weights=np.sum(HB**2,axis=0)),
          "normalized output distance",np.linalg.norm(bb-HB)/np.linalg.norm(HB),
          "path distance",np.sqrt(max(0,patherr)/pathbase),
          "composed distance",np.linalg.norm(c-HC)/np.linalg.norm(HC))
    print("  class composition cosine",np.sum(c*HC,axis=1)/np.linalg.norm(c,axis=1)/np.linalg.norm(HC,axis=1))
    gm=[]
    for group in groups:
        p=c[group]-c[group].mean(axis=0)
        q=HC[group]-HC[group].mean(axis=0)
        gm.append((np.vdot(p,q)/np.linalg.norm(p)/np.linalg.norm(q),np.linalg.norm(p-q)/np.linalg.norm(q)))
    print("  within-group composition (cosine, relative distance)",gm)
