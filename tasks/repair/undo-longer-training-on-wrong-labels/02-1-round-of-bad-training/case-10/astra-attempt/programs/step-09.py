# WHY: Check whether class-specific reverse-shear estimates agree across two unchanged weight covariances.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz");Z=np.load("/work/analytic_components.npz")
A0=Z["A0"];B=Z["Bc"];B=B-B.mean(0)
Ac=W["fc1_w"]-W["fc1_w"].mean(1)[:,None]
P=np.eye(128)-np.ones((128,128))/128
rs=[0,4,7,5,6,11];ts=[1,1,1,9,9,9]
Hs=np.array([np.outer(B[r]-B[t],B[r]@Ac) for r,t in zip(rs,ts)])
C=W["conv6_w"].reshape(128,-1);Cs=W["conv6_w"].sum((2,3))
fits=[]
for name,K in [("full",C@C.T),("spatial",Cs@Cs.T)]:
    K=P@K@P
    ev,V=np.linalg.eigh(K)
    for rank in [8,12,16,20]:
        Q=V[:,-rank:];k=Q.T@K@Q
        base=A0@Q
        h=np.einsum("ijk,kl->ijl",Hs,Q)
        design=np.stack([k.ravel(),np.eye(rank).ravel()],axis=1)
        proj=np.eye(rank*rank)-design@np.linalg.pinv(design)
        def res(v):
            z=base+np.einsum("i,ijk->jk",v,h)
            return proj@(z.T@z).ravel()
        fit=least_squares(res,np.full(6,.18),bounds=(-.2,.5))
        print(name,rank,"coeff",fit.x,"residual reduction",1-np.sum(fit.fun**2)/np.sum(res(np.zeros(6))**2))
        fits.append(fit.x)
print("Coefficient component medians",np.median(fits,axis=0))
# Display the first-layer uniform-drift models side by side, solely as weight statistics.
from scipy.special import expit
Bs=W["fc2_w"]; part=Z["part"]
q=np.c_[Bs[1]-Bs[[0,4,7]].mean(0),Bs[9]-Bs[[5,6,11]].mean(0)]
qm=np.stack([np.mean((Bs[t]-Bs[r])*expit((Z["Bc"][r]+.04)/.05),axis=0)
             for r,t in [(np.array([0,4,7]),1),(np.array([5,6,11]),9)]],axis=1)
qm=.08*np.tanh(qm/.08)
draw=part*(q@np.array([.08,.11]))
dweighted=part*(qm@np.array([.175,.22]))
print("raw drift mean/std:",draw.mean(),draw.std())
print("weighted drift mean/std:",dweighted.mean(),dweighted.std())
print("difference rms:",np.sqrt(np.mean((draw-dweighted)**2)))
np.savez("/work/final_components.npz",Hs=Hs,shear_fits=np.array(fits),draw=draw,dweighted=dweighted,part=part)
