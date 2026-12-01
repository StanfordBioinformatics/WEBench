# WHY: Cross-validate balanced-Gram weight completion, including recovered initialization terms.
import numpy as np,pickle,itertools
from scipy.fft import dct
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
B=S["W2"];B0=I["W2"]
Gdict={n:X.T@X for n,X in features.items() if n in ["B","dB","CB","DCB","dCB","CdB","DCdB","dB_dbproj","B_bproj"]}
Gdict["balance"]=B.T@B-B0.T@B0
Gdict["cross"]=B0.T@(B-B0)+(B-B0).T@B0
Gdict["init"]=B0.T@B0
for name in ["DCB","CB","dCB"]:
    G=Gdict[name];ev,U=np.linalg.eigh(G)
    for rank in [1,2,3,4]:
        Gdict[name+str(rank)]=(U[:,-rank:]*ev[-rank:])@U[:,-rank:].T
# Standardize predictor Gram matrices to comparable pairwise scale.
pair=np.triu_indices(12,1)
for n in Gdict:
    Gdict[n]=Gdict[n]/max(np.std(Gdict[n][pair]),1e-10)
groups=[(n,) for n in Gdict]
groups += [("balance",n) for n in ["DCB1","DCB2","CB2","dB","cross"]]
groups += [("B","DCB2"),("B","dB"),("B","init"),("balance","DCB2","dB")]
out={}
def reconstruct(tr,te,cols,names,initfactor,gramridge,rowridge,intercept):
    X=Y[:,cols]; X0=Y0[:,cols]
    target=X@X.T-initfactor*(X0@X0.T)
    ii,jj=np.triu_indices(len(tr),1);ii=tr[ii];jj=tr[jj]
    Z=np.stack([Gdict[n][ii,jj] for n in names],1)
    Zt=np.stack([Gdict[n][np.ix_(te,tr)].ravel() for n in names],1)
    if intercept:Z=np.c_[Z,np.ones(len(Z))];Zt=np.c_[Zt,np.ones(len(Zt))]
    coef=np.linalg.solve(Z.T@Z+gramridge*np.eye(Z.shape[1]),Z.T@target[ii,jj])
    g=(Zt@coef).reshape(len(te),len(tr))+initfactor*(X0[te]@X0[tr].T)
    base=initfactor*X0[te]
    Q=X[tr]@X[tr].T
    scale=max(np.trace(Q)/len(tr),1e-8)
    return base+(g-base@X[tr].T)@np.linalg.solve(Q+rowridge*scale*np.eye(len(tr)),X[tr])
for band in ["mean","temporal","high","bias"]:
    cols=bands[band];best=[]
    for ns in groups:
        for initfactor in [0,1]:
            for intercept in [False,True]:
                for gr in [0.1,3]:
                    for rr in [0.1,1,3]:
                        errors=[]
                        for j in good:
                            tr=good[good!=j]
                            pred=reconstruct(tr,[j],cols,ns,initfactor,gr,rr,intercept)[0]
                            errors.append(pred-Y[j,cols])
                        mse=np.mean(np.square(errors))
                        spec=(ns,initfactor,intercept,gr,rr)
                        best.append((mse,spec,np.array(errors)))
    best.sort(key=lambda a:a[0])
    out[band]=best
    print("\nBAND",band)
    for mse,spec,err in best[:5]:
        ns,initf,inter,gr,rr=spec
        pred=reconstruct(good,bad,cols,ns,initf,gr,rr,inter)
        print(mse,spec,"pred",np.round(pred,4) if band in ["mean","bias"] else "norm "+str(np.round(np.linalg.norm(pred,axis=1),4)))
with open("/work/gram_reconstruction.pkl","wb") as f:pickle.dump((out,Gdict),f)
open("/work/gram_reconstruct_function.txt","w").write("reconstruction formula stored in audited block")
