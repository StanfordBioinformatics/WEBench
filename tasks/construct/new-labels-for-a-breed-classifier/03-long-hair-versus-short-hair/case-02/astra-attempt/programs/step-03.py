# WHY: Compare analytic, weight-only contrast corrections and their sensitivity to nuisance directions.
import numpy as np
D=np.load("/work/weight_analysis.npz")
F,b,A,c,y=(D[k] for k in ["F","b","A","c","y"])
F=F-F.mean(axis=0); b=b-b.mean()
G=F@F.T
q=np.diag(G).copy(); q-=q.mean()
n=np.linalg.norm(A,axis=1)
r=A.sum(axis=1)
V=np.c_[np.ones(128), n, r, c]
T=F@V
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Correlations: [head norm^2, bias, outgoing sums, incoming norms, incoming sums, incoming bias]")
print(np.corrcoef(np.c_[q,b,T].T))
print("Nuisance label alignments:", [y@z/(np.linalg.norm(y)*np.linalg.norm(z)) for z in [q,*T.T]])
print("Centered squared norm vector:",q)
d0=y@F
for lam in [.25,.5,1.0]:
    R=np.linalg.inv(G+lam*np.eye(20))
    a0=R@y
    for name,z in [("none",None),("norm-calibration",q),("common-shift",T[:,0]),("incoming-sum",T[:,2])]:
        a=a0.copy()
        if z is not None:
            a-=R@z*(z@a)/(z@R@z)
        d=a@F
        scale=np.linalg.norm(d)
        print("ridge",lam,name,
              "cosine",d@d0/(scale*np.linalg.norm(d0)),
              "bias",a@b/scale,"weight-sum",d.sum()/scale,
              "norm-contrast",a@q/scale)
        print("signed normalized weight alignments:",y*(F@d)/np.linalg.norm(F,axis=1)/scale)
        print("coefficients:",a)
H=A@A.T
vh,Qh=np.linalg.eigh(H)
print("Top fc1 singular modes and head-energy fractions")
for j in range(1,17):
    v=Qh[:,-j]
    print(j, np.sqrt(vh[-j]), np.linalg.norm(F@v)**2/np.linalg.norm(F)**2,
          (d0@v)**2/np.linalg.norm(d0)**2)
for ridge in [.1,.3,1.]:
    P=H@np.linalg.inv(H+ridge*np.eye(128))
    Fd=F@P
    Gd=Fd@Fd.T
    a=np.linalg.solve(Gd+.5*np.eye(20),y)
    d=a@Fd
    print("fc1-denoised",ridge,"cosine to mean",d@d0/np.linalg.norm(d)/np.linalg.norm(d0),
          "sum",d.sum()/np.linalg.norm(d))
    print("signed original-weight cosines:", y*(F@d)/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)))
