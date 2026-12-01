# WHY: Measure jackknife stability of the missing-weight forecasts using only intact parameter rows.
import numpy as np,json,sys
sys.path.insert(0,"/work")
from spectral_model import spectral_prior
from ard_model import features as ard_features,ard_predict
Z=np.load("/work/reconstruction_data.npz");Xtra=np.load("/work/extra_features.npz");S=np.load("/work/scalar_descriptors.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
cols=np.array([0,1,2,3,4,5,48,49,50,51,52,53,96])
Fs={n:Z["F_"+n] for n in ["B","dB","CB","dCB","ECB","EdCB","CdB"]}
Fs["CBwhite"]=Xtra["F_CB_Bwhite0.5"];Fs["ECBwhite"]=Xtra["F_ECB_Bwhite0.5"]
feat={k:S[k] for k in S.files}
for nm in ["CB","dCB","ECB"]:
    _,s,vt=np.linalg.svd(Z["F_"+nm],full_matrices=False)
    for k in range(6):feat[nm+"PC"+str(k+1)]=vt[k]*s[k]
kc=json.load(open("/work/coefficient_kernel_cv.json"));lc=json.load(open("/work/coefficient_cv.json"))
def kp(meta,tr):
    name,norm,power,lam,alpha=meta
    H=Fs[name].T@Fs[name]
    if norm:H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
    ev,U=np.linalg.eigh(H);K=(U*np.maximum(ev,1e-12)**power)@U.T;K/=np.mean(np.diag(K))
    return alpha*A0+K[:,tr]@np.linalg.solve(K[np.ix_(tr,tr)]+lam*np.eye(len(tr)),A[tr]-alpha*A0[tr])
def lp(col,names,own,ridge,tr):
    XX=np.stack([feat[n] for n in names],axis=1) if names else np.empty((12,0))
    if own:XX=np.c_[XX,A0[:,col]]
    if XX.shape[1]:XX=(XX-XX[good].mean(0))/np.maximum(XX[good].std(0),1e-8)
    XX=np.c_[XX,np.ones(12)]
    reg=ridge*np.eye(XX.shape[1]);reg[-1,-1]=ridge*.01
    c=np.linalg.solve(XX[tr].T@XX[tr]+reg,XX[tr].T@A[tr,col])
    return XX@c
sets=[good]+[good[good!=j] for j in good]
pred={n:np.zeros((10,3,len(cols))) for n in ["kernel","linear","spectral","ard","DC_CB","DC_PC","DC_aff"]}
ar=json.load(open("/work/ard_cv.json"))
for ti,tr in enumerate(sets):
    sp=spectral_prior(tr,4,.01,False,False)
    for n in pred:pred[n][ti]=sp[np.ix_(bad,cols)]
    for ci,col in enumerate(cols):
        pred["kernel"][ti,:,ci]=kp(kc[str(col)][0][1],tr)[bad,col]
        r=lc[str(col)][0]
        pred["linear"][ti,:,ci]=lp(col,r[1],r[2],r[3],tr)[bad]
    for gn,ix in [("HRshape",np.arange(1,6)),("StepShape",np.arange(49,54))]:
        r=ar[gn][0];T=ard_features(Fs[r[1]],r[2],r[3])
        pp=ard_predict(T,tr,ix,r[4])[0]
        for c in ix:pred["ard"][ti,:,np.flatnonzero(cols==c)[0]]=pp[bad,np.flatnonzero(ix==c)[0]]
    for col in [0,48]:
        ci=np.flatnonzero(cols==col)[0]
        pred["DC_CB"][ti,:,ci]=lp(col,["CBPC1"],True,1,tr)[bad]
        pred["DC_PC"][ti,:,ci]=lp(col,["pc1","pc2"],False,.3,tr)[bad]
        pred["DC_aff"][ti,:,ci]=lp(col,["pc1","B_aff"],False,.3,tr)[bad]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for ci,col in enumerate(cols):
    print("coef",col)
    for n in ["kernel","linear","ard"]:
        vals=pred[n][1:,:,ci];se=np.sqrt(8*np.var(vals,axis=0))
        print(n,"full",pred[n][0,:,ci],"jackknife SE",se)
    if col==48:
        for n in ["DC_CB","DC_PC","DC_aff"]:
            print(n,"full",pred[n][0,:,ci],"SE",np.sqrt(8*np.var(pred[n][1:,:,ci],axis=0)))
np.savez("/work/jackknife_forecasts.npz",cols=cols,**pred)
