# WHY: Form regularized ensembles of weight-only reconstructions and write valid repair candidates.
import numpy as np,pickle
from scipy.optimize import minimize
from scipy.fft import idct
S=np.load("/work/source.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
with open("/work/gain_kernel_models.pkl","rb") as f:gain,gbands=pickle.load(f)
with open("/work/weighted_models.pkl","rb") as f:weighted,wbands,new=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
def family(name):
    if name in ["B","B_bproj"]:return "outgoing"
    if name in ["dB","dB_dbproj"]:return "updates"
    if name in ["CB","dCB"]:return "hidden_templates"
    if name in ["CdB","DCdB"]:return name
    if name=="DCB":return "class_templates"
    if name=="Bgramdiffpos":return "balanced"
    if name.startswith("back"):return "backprojection"
    if name.startswith(("Cnorm","dCnorm","Cpath")):return "hidden_importance_"+name.split("_")[-1]
    if name.startswith("DCnorm"):return "class_importance_"+name.split("_")[-1]
    if name.startswith("Dnorm"):return "output_importance_"+name.split("_")[-1]
    return name
records={}
for band in ["mean","bias","HR1_3","ST1_2"]:
    v=[]
    if band in ["mean","bias"]:
        for sc,idx in results[band]:
            spec,pred,err=models[idx];cols=bands[band]
            v.append((sc,spec,pred[:,cols],err[:,cols]))
    else:v.extend(gain[band])
    v.extend(weighted[band])
    best={}
    for r in v:
        key=family(r[1][0])
        if key not in best or r[0]<best[key][0]:best[key]=r
    rs=sorted(best.values(),key=lambda z:z[0])
    records[band]=[r for r in rs if r[0]<=3*rs[0][0]][:8]
def solvew(E,prior,reg):
    # E: units x coefficients x models; targets are held-out weight residuals.
    Q=np.einsum("ucm,ucn->mn",E,E)/(E.shape[0]*E.shape[1])
    scale=np.mean(np.diag(Q))
    fun=lambda w: w@Q@w+reg*scale*np.sum((w-prior)**2)
    jac=lambda w:2*Q@w+2*reg*scale*(w-prior)
    sol=minimize(fun,prior,jac=jac,method="SLSQP",bounds=[(0,1)]*len(prior),
                 constraints={"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones_like(w)},
                 options={"ftol":1e-13,"maxiter":300})
    return sol.x
ensemble={}; ensdetails={}
for band,rs in records.items():
    E=np.stack([r[3] for r in rs],axis=2)
    scores=np.array([r[0] for r in rs])
    prior=np.exp(-(scores/scores.min()-1));prior/=prior.sum()
    cv=[]
    for reg in [0,.01,.03,.1,.3,1,3,10,100]:
        er=[]
        for j in range(9):
            w=solvew(np.delete(E,j,axis=0),prior,reg)
            er.append(E[j]@w)
        units=np.mean(np.square(er),axis=1)
        cv.append((units.mean(),reg,units.std(ddof=1)/3))
    best=min(cv)
    allowed=[v for v in cv if v[0]<=best[0]+best[2]]
    chosen=max(allowed,key=lambda v:v[1])
    w=solvew(E,prior,chosen[1])
    pred=sum(wi*r[2] for wi,r in zip(w,rs))
    ensemble[band]=pred;ensdetails[band]=(rs,w,cv,chosen)
    print("\nENSEMBLE",band,"meta weight-CV",cv,"selected",chosen)
    for wi,r in zip(w,rs):print("weight",round(wi,4),"MSE",round(r[0],6),r[1])
    print("pred",np.round(pred/(np.sqrt(48) if band=="mean" else 1),5))
# Conservative tensor completion: stable mean/bias fits and pooled temporal reconstruction.
_,mi=results["mean"][0];_,bi=results["bias"][0]
P=Y0[bad].copy()
P[:,[0,48]]=models[mi][1][:,[0,48]]
P[:,96]=models[bi][1][:,96]
for band in ["HR4_10","ST3_10","HR11_47","ST11_47"]:
    P[:,gbands[band]]=gain[band][0][2]
pooled=gain["temporal"][0][2]
P[:,[1,2,3]]=pooled[:,:3]
P[:,[49,50]]=pooled[:,7:9]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1
def save(path,P):
    A=S["W1"].copy();b=S["b1"].copy()
    A[bad]=idct(P[:,:96].reshape(3,2,48),axis=2,norm="ortho").reshape(3,96)
    b[bad]=P[:,96]
    np.savez(path,corrupt_mask=mask,W1=A,b1=b)
    return A,b
Ac,bc=save("/work/conservative.npz",P)
Pf=P.copy()
for band,cols in [("mean",[0,48]),("bias",[96]),("HR1_3",[1,2,3]),("ST1_2",[49,50])]:
    Pf[:,cols]=ensemble[band]
Af,bf=save("/work/ensemble.npz",Pf)
save("/work/answer.npz",Pf)
print("\nconservative norms/bias",np.linalg.norm(Ac[bad],axis=1),bc[bad])
print("ensemble norms/bias",np.linalg.norm(Af[bad],axis=1),bf[bad])
with open("/work/ensemble_details.pkl","wb") as f:pickle.dump((ensdetails,P,Pf),f)
