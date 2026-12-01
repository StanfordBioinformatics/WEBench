# WHY: Assemble weight-only reconstruction forecasts and choose regularized ensembles using held-out healthy weights.
import numpy as np,json,sys
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from spectral_model import spectral_prior
from ard_model import features as ard_features,ard_predict
Z=np.load("/work/reconstruction_data.npz");Xtra=np.load("/work/extra_features.npz");S=np.load("/work/scalar_descriptors.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
cols=[0,1,2,3,4,5,48,49,50,51,52,53,96]
Fs={n:Z["F_"+n] for n in ["B","dB","CB","dCB","ECB","EdCB","CdB"]}
Fs["CBwhite"]=Xtra["F_CB_Bwhite0.5"];Fs["ECBwhite"]=Xtra["F_ECB_Bwhite0.5"]
def kernel_predict(meta):
    name,norm,power,lam,alpha=meta
    F=Fs[name];H=F.T@F
    if norm:H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
    ev,U=np.linalg.eigh(H);K=(U*np.maximum(ev,1e-12)**power)@U.T;K/=np.mean(np.diag(K))
    pred=np.empty_like(A)
    for j in range(12):
        tr=good[good!=j]
        c=np.linalg.solve(K[np.ix_(tr,tr)]+lam*np.eye(len(tr)),K[tr,j])
        pred[j]=alpha*A0[j]+c@(A[tr]-alpha*A0[tr])
    return pred
feat={k:S[k] for k in S.files}
for nm in ["CB","dCB","ECB"]:
    _,s,vt=np.linalg.svd(Z["F_"+nm],full_matrices=False)
    for k in range(6):feat[nm+"PC"+str(k+1)]=vt[k]*s[k]
def linear_predict(col,names,own,ridge):
    XX=np.stack([feat[n] for n in names],axis=1) if names else np.empty((12,0))
    if own:XX=np.c_[XX,A0[:,col]]
    if XX.shape[1]:XX=(XX-XX[good].mean(0))/np.maximum(XX[good].std(0),1e-8)
    XX=np.c_[XX,np.ones(12)]
    pred=np.zeros(12)
    for j in range(12):
        tr=good[good!=j]
        reg=ridge*np.eye(XX.shape[1]);reg[-1,-1]=ridge*.01
        c=np.linalg.solve(XX[tr].T@XX[tr]+reg,XX[tr].T@A[tr,col])
        pred[j]=XX[j]@c
    return pred
spectral=np.empty_like(A)
for j in range(12):spectral[j]=spectral_prior(good[good!=j],4,.01,False,False)[j]
groupcols={"HRshape":np.arange(1,6),"StepShape":np.arange(49,54),
           "HRmid":np.arange(6,16),"StepMid":np.arange(54,64),
           "HRhigh":np.arange(16,48),"StepHigh":np.arange(64,96)}
ard=spectral.copy()
ar=json.load(open("/work/ard_cv.json"))
for gn,ix in groupcols.items():
    r=ar[gn][0];T=ard_features(Fs[r[1]],r[2],r[3])
    for j in range(12):
        ard[j,ix]=ard_predict(T,good[good!=j],ix,r[4])[0][j]
kern=spectral.copy();kc=json.load(open("/work/coefficient_kernel_cv.json"))
for col in cols:kern[:,col]=np.array(kc[str(col)][0][2])
for gn in ["HRmid","StepMid","HRhigh","StepHigh"]:
    kern[:,groupcols[gn]]=kernel_predict(kc[gn][0][1])[:,groupcols[gn]]
lin=spectral.copy();lc=json.load(open("/work/coefficient_cv.json"))
for col in cols:
    r=lc[str(col)][0];lin[:,col]=linear_predict(col,r[1],r[2],r[3])
bma=spectral.copy();N=np.load("/work/nested_prediction.npz")
bma[np.ix_(good,N["cols"])]=N["outer"];bma[np.ix_(bad,N["cols"])]=N["pred"]
pool={"kernel":kern,"linear":lin,"ard":ard,"spectral":spectral,"BMA":bma}
# Supplement the modality means with low-complexity affine descriptors.
dcCB=spectral.copy();dcPC=spectral.copy();dcAff=spectral.copy()
for col in [0,48]:
    dcCB[:,col]=linear_predict(col,["CBPC1"],True,1)
    dcPC[:,col]=linear_predict(col,["pc1","pc2"],False,.3)
    dcAff[:,col]=linear_predict(col,["pc1","B_aff"],False,.3)
pool.update({"DC_CB":dcCB,"DC_PC":dcPC,"DC_aff":dcAff})
np.savez("/work/forecast_pool.npz",**pool)
def blend_fit(P,y,reg):
    m=P.shape[1];prior=np.ones(m)/m
    def f(z):
        e=P@z-y
        return np.mean(e**2)+reg*np.sum((z-prior)**2),2*P.T@e/len(y)+2*reg*(z-prior)
    o=minimize(f,prior,jac=True,bounds=[(0,1)]*m,constraints={"type":"eq","fun":lambda z:z.sum()-1,"jac":lambda z:np.ones(m)},
               method="SLSQP",options={"ftol":1e-12,"maxiter":200})
    return o.x
ensemble=ard.copy();info={}
for col in cols:
    names=["kernel","linear","ard","spectral","BMA"]
    if col in [0,48]:names+=["DC_CB","DC_PC","DC_aff"]
    # The bias has a strong common-kernel relation, avoiding unrelated shape models.
    if col==96:names=["kernel","linear","BMA"]
    P=np.stack([pool[n][:,col] for n in names],axis=1)
    y=A[good,col];best=None
    for relative in [.01,.03,.1,.3,1]:
        reg=relative*np.var(y)
        cv=[]
        for q,j in enumerate(good):
            take=np.arange(9)!=q
            z=blend_fit(P[good][take],y[take],reg)
            cv.append(P[j]@z)
        loss=float(np.mean((cv-y)**2))
        if best is None or loss<best[0]:best=(loss,relative,reg)
    z=blend_fit(P[good],y,best[2]);ensemble[:,col]=P@z
    info[col]={"error":best[0],"relative":best[1],"names":names,"weights":z.tolist(),"pred":ensemble[bad,col].tolist()}
    print("coef",col,"MSE",round(best[0],6),"mix",[(n,round(float(v),3)) for n,v in zip(names,z)],"missing",ensemble[bad,col])
np.save("/work/ensemble_dct.npy",ensemble)
json.dump(info,open("/work/ensemble_info.json","w"))
print("Proposed repaired row norms",np.linalg.norm(ensemble[bad,:96],axis=1))
print("Proposed biases",ensemble[bad,96])
