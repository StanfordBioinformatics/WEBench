# WHY: Summarize only saved EXECUTE outputs, with no weight updates.
import numpy as np
N=2.777888055906951
def get(p,k): return np.load(f"/work/pass_{p}.npz")[k]
Y0=np.concatenate([get(p,"source__outputs") for p in [1,5,8,11,14]])
T0=np.concatenate([get(p,"cand_a12__outputs") for p in [2,6,9,12,15]])
Yv=np.concatenate([get(p,"source__outputs") for p in range(17,27,2)])
Tv=np.concatenate([get(p,"answer__outputs") for p in range(18,27,2)])
for label,Y,T in [("new validation",Yv,Tv),("all measured",np.vstack((Y0,Yv)),np.vstack((T0,Tv)))]:
    err2=np.mean((T-Y)**2,axis=1); r=np.sqrt(err2)/N
    print(label,"n",len(Y),"RMS/N",np.sqrt(err2.mean())/N,
          "RMS upper/N",np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(Y)))/N,
          "max/N",max(r),"disagreements",np.sum(T.argmax(1)!=Y.argmax(1)),
          "tail",np.sum(r>.1))
