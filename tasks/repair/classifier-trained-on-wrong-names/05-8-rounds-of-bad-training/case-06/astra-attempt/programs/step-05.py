# WHY: Estimate group mixing from weight covariances under a stated exchangeable-within-group model.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
S=C[groups[:,:3]].mean(1); T=C[groups[:,3]]
s=S.mean(0); t=T.mean(0); Sc=S-s; Tc=T-t
Q=C[groups[:,:3]]-S[:,None,:]; Q=Q.reshape(9,128)
u,sv,v=np.linalg.svd(F,full_matrices=False)
m=F.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("Estimated noise scale and spectral edge",np.median(sv)/(.807945*np.sqrt(128)),2*np.median(sv)/.807945)
for k in [4,5,6,7,8,9,10,12,16,32,64,128]:
    P=u[:,:k]
    sp=Sc@P; tp=Tc@P; qp=Q@P
    # v = variance of a four-member within-group component.
    vclass=np.sum(qp*qp)/8.
    a=np.sum(sp*sp)/3.-(2./27.)*vclass
    cross=np.sum(sp*tp)/3.
    tv=np.sum(tp*tp)/3.
    def eq(x):
        kap,eps=x
        return [kap*a-(2./9.)*eps*vclass-cross,
                kap*kap*a+(2./3.)*eps*eps*vclass-tv]
    fit=least_squares(eq,[1.2,.5],bounds=([0,0],[5,5]),xtol=1e-13,ftol=1e-13,gtol=1e-13)
    kap,eps=fit.x
    ta=4/(kap+3*eps); sa=3*(kap-eps)/(kap+3*eps)
    dp=(t-s)@P
    mp=m@P
    dpres=dp-(dp@mp)/(mp@mp)*mp
    print("k",k,"groupvar",a,"classvar",vclass,"kappa/epsilon",fit.x,
          "inverse T/S",ta,sa,"fitres",np.linalg.norm(fit.fun),
          "d-norm / orth-mean",np.linalg.norm(dp),np.linalg.norm(dpres),
          "expected healthy d norm",np.sqrt(16*vclass/27))
print("Directional common-gap after removing incoming mean, first 16 modes")
dp=(t-s)@u[:,:16]; mp=m@u[:,:16]
print(dp-(dp@mp)/(mp@mp)*mp)
print("Target avg after removing incoming mean, first 16 modes")
tp=t@u[:,:16]
print(tp-(tp@mp)/(mp@mp)*mp)
print("Within-source component by group in first 9 incoming modes")
for gi,g in enumerate(groups):
    print(g, np.sum((Q[3*gi:3*gi+3]@u[:,:9])**2),
          "S", np.round(Sc[gi]@u[:,:9],3),"T",np.round(Tc[gi]@u[:,:9],3))
