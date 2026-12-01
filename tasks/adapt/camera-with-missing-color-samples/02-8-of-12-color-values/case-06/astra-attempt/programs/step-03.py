# WHY: Derive input-moment proxies algebraically from supplied conv1 and BN weight tensors; no examples, activations, or network evaluations are used.
import numpy as np
K = np.asarray(W["conv1_w"]).reshape(96,12)
v = np.asarray(W["bn1_var"])
m = np.asarray(W["bn1_mean"])
mu_full = np.linalg.lstsq(K,m,rcond=None)[0]
Kdc = np.asarray(W["conv1_w"]).sum(axis=(2,3))
mu_rgb = np.linalg.lstsq(Kdc,m,rcond=None)[0]
print("Standardised mean, full patch:\n", mu_full.reshape(3,2,2))
print("Spatially constant RGB mean:",mu_rgb)
print("Mean residual RMS, full/constant:",
      np.sqrt(np.mean((K@mu_full-m)**2)),
      np.sqrt(np.mean((Kdc@mu_rgb-m)**2)))

pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
for label,scale in [("unweighted",np.ones(96)),("relative",1/v)]:
    x = np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
    S = np.zeros((12,12))
    for value,(i,j) in zip(x,pairs):
        S[i,j]=S[j,i]=value
    print(label,"full covariance eigenvalues",np.linalg.eigvalsh(S))
    print(label,"relative residual RMS",np.sqrt(np.mean(((D@x-v)/v)**2)))

H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
Km = np.einsum("ocs,ms->ocm",K.reshape(96,3,4),H)
mpairs = [(q,i,j) for q in range(4) for i in range(3) for j in range(i,3)]
Dm = np.stack([Km[:,i,q]*Km[:,j,q]*(1 if i==j else 2)
               for q,i,j in mpairs],axis=1)
print("Moment-system condition number:",np.linalg.cond(Dm/v[:,None]))
for label,scale in [("unweighted",np.ones(96)),("relative",1/v)]:
    x = np.linalg.lstsq(Dm*scale[:,None],v*scale,rcond=None)[0]
    Sm = np.zeros((4,3,3))
    for value,(q,i,j) in zip(x,mpairs):
        Sm[q,i,j]=Sm[q,j,i]=value
    print(label,"relative residual RMS",np.sqrt(np.mean(((Dm@x-v)/v)**2)))
    for q in range(4):
        print(label,"mode",q,"\n",Sm[q],"\neigenvalues",np.linalg.eigvalsh(Sm[q]))
np.savez("/work/moment_analysis.npz",K=K,v=v,m=m,H=H,Km=Km,Dm=Dm,
         mpairs=np.asarray(mpairs),mu_rgb=mu_rgb,mu_full=mu_full)
