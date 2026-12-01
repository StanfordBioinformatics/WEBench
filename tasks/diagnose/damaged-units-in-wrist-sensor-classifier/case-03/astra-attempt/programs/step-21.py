# WHY: Test weight-transport identities and cross-validate parameter reconstruction from initial/final cross-products.
import numpy as np
Z=np.load("/work/reconstruction_data.npz"); D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
A=Z["A"]; A0=Z["A0"]; good=Z["good"]; bad=Z["bad"]
B=D["W2"];B0=I["W2"];C=D["W3"];C0=I["W3"];E=D["W4"];E0=I["W4"]
trans={
"B0_dB":B0.T@(B-B0),
"B_dB":B.T@(B-B0),
"dB_B0":(B-B0).T@B0,
"CB_cross":(C0@B0).T@(C@B)-(C0@B0).T@(C0@B0),
"CB_reverse":(C@B).T@(C0@B0)-(C0@B0).T@(C0@B0),
"ECB_cross":(E0@C0@B0).T@(E@C@B)-(E0@C0@B0).T@(E0@C0@B0),
"ECB_reverse":(E@C@B).T@(E0@C0@B0)-(E0@C0@B0).T@(E0@C0@B0),
}
ix=np.ix_(good,good); mask=~np.eye(9,dtype=bool)
T=(A-A0)@A0.T
print("Transport correlations",[(k,round(np.corrcoef(T[ix][mask],M[ix][mask])[0,1],4)) for k,M in trans.items()])
w=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
results=[]
for name,M in trans.items():
    for diagonal in [True,False]:
        MM=M.copy()
        if not diagonal:np.fill_diagonal(MM,0)
        MM/=np.linalg.norm(MM)/np.sqrt(12)
        V=MM@A0
        for bw in [1,2,4,8,16,100]:
            for ridge in [.0001,.001,.01,.1,1]:
                out=np.zeros_like(A)
                for j in good:
                    train=good[good!=j]
                    for m in range(2):
                        for k in range(48):
                            kk=np.arange(48); ww=np.exp(-.5*((kk-k)/bw)**2)
                            take=ww>1e-5; cols=m*48+kk[take]
                            x=np.c_[A0[np.ix_(train,cols)].ravel(),V[np.ix_(train,cols)].ravel()]
                            y=A[np.ix_(train,cols)].ravel()
                            wt=np.tile(ww[take],len(train))
                            co=np.linalg.solve(x.T@(wt[:,None]*x)+ridge*np.eye(2),x.T@(wt*y)+ridge*np.array([1.,0.]))
                            out[j,m*48+k]=np.array([A0[j,m*48+k],V[j,m*48+k]])@co
                    out[j,96]=A0[j,96]
                err=out[good]-A[good]
                results.append((float(np.mean(err**2@w)),name,diagonal,bw,ridge,
                                float(np.mean(err[:,[0,48]]**2)),float(np.mean(err[:,:96]**2))))
results.sort()
print("Best transport CV: smooth error,name,diagonal,bandwidth,ridge,DC error,total weight error")
for r in results[:15]:print(r)
np.savez("/work/transport_matrices.npz",**trans)
import json
json.dump(results,open("/work/transport_cv.json","w"))
