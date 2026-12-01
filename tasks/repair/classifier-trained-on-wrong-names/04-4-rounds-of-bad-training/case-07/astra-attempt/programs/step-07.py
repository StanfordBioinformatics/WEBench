# WHY: Estimate a coupled incoming/outgoing weight correction from cross-layer parameter moments, not from network behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"]; B=z["B"]; Aw=A[:,:128]; Bw=B[:,:128]
g=[[0,3,6,7],[1,2,5,11],[10,4,8,9]]
w=[0,1,10]; l=[2,3,4,5,6,7,8,9,11]
d=Bw[w].mean(0)-Bw[l].mean(0); m=Aw.mean(1); ab=A[:,-1]
print("d,m,b stats")
print(np.column_stack([[d.mean(),m.mean(),ab.mean()],[d.std(),m.std(),ab.std()]]))
print("covariance",np.cov(np.vstack([m,d,ab]),bias=True))
for yname,y in [("m",m),("bias",ab)]:
    c=np.linalg.lstsq(np.column_stack([np.ones(128),d]),y,rcond=None)[0]
    print(yname,"regress on d",c,"resid_sd",np.std(y-c[0]-c[1]*d))
# Contrasts that do not involve a retained label estimate the size of ordinary class-specific weight variation.
contr=[]
for gg in g:
    for i in range(1,4):
        for j in range(i+1,4):
            v=Bw[gg[i]]-Bw[gg[j]]
            contr.append(v)
            print("loser pair",gg[i],gg[j],"mean/std/corr_m",v.mean(),v.std(),np.corrcoef(v,m)[0,1])
print("pair rms sd",np.sqrt(np.mean([v.var() for v in contr])))
# Symmetric inverse of a two-variable bilinear amplification, derived from weight covariance.
rho=np.corrcoef(m,d)[0,1]; s=.5*np.arctanh(rho)
c=np.cosh(s); sh=np.sinh(s)
acoef=(m.std()/d.std())*np.tanh(s)
bcoef=(d.std()/m.std())*np.tanh(s)
print("rho, inverse hyperbolic parameter, cosh",rho,s,c)
print("normalized inverse m'=m-a*d; d'=d-b*m",acoef,bcoef)
mnew=m-acoef*d
r=d.mean()+bcoef*(m-m.mean())
dnew=d-r
print("corrected weight moments",mnew.mean(),mnew.std(),dnew.mean(),dnew.std(),"corr",np.corrcoef(mnew,dnew)[0,1])
print("r range/negative count",r.min(),r.max(),(r<0).sum())
print("A rowmean-bias ratio of d regression",np.cov(ab,d,bias=True)[0,1]/np.cov(m,d,bias=True)[0,1])
print("bias means by groups",[(B[gg[0],-1], B[gg[1:],-1].mean()) for gg in g])
np.savez("/work/coupled_moments.npz",d=d,m=m,acoef=acoef,bcoef=bcoef,cosh=c,r=r)
