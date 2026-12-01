# WHY: Estimate row means and biases from retained weight summaries, then write the weight-only reconstruction.
import numpy as np
from itertools import combinations
D=np.load("/work/source_weights.npz")
A=D["W1"];B=D["W2"];C=D["W3"];E=D["W4"];b=D["b2"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
lost=D["lost_units"].astype(int)
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
feat={"mean":C.mean(0),"biasproj":C.T@D["b3"],"norm":np.linalg.norm(C,axis=0)}
for t in [.05,.1,.2,.4]:
    feat["tanh"+str(t)]=np.tanh(C/t).mean(0)
for power in [1,2]:
    w=np.linalg.norm(E-E.mean(0),axis=0)**power;w/=w.sum()
    feat["weighted"+str(power)]=w@C
names=list(feat);X=np.array([feat[n] for n in names]).T
xm=X[active].mean(0);xs=X[active].std(0);X=(X-xm)/xs
Y=np.c_[B.mean(1),b]
def estimate(cols,reg,keep,test,which):
    Z=np.c_[np.ones(len(keep)),X[np.ix_(keep,cols)]]
    Zt=np.c_[np.ones(len(test)),X[np.ix_(test,cols)]]
    R=reg*np.eye(Z.shape[1]);R[0,0]=1e-10
    return Zt@np.linalg.solve(Z.T@Z+R,Z.T@Y[keep,which])
chosen=[]
for which in range(2):
    records=[]
    for n in [1,2]:
      for cols in combinations(range(len(names)),n):
       for reg in [.1,1,3,10,30]:
        er=de=0.
        for test in masks:
            keep=np.setdiff1d(active,test)
            pred=estimate(cols,reg,keep,test,which)
            er+=np.sum((pred-Y[test,which])**2)
            de+=np.sum((Y[test,which]-Y[active,which].mean())**2)
        records.append((1-er/de,cols,reg))
    records.sort(reverse=True)
    print("target",["row mean","b2"][which],"top")
    for score,cols,reg in records[:8]:
        print(round(score,4),[names[c] for c in cols],reg,
              "lost forecast",np.round(estimate(cols,reg,active,lost,which),5))
    # Average the three best distinct feature subsets to reduce estimator variance.
    selections=[];seen=set()
    for row in records:
        if row[1] not in seen:
            seen.add(row[1]);selections.append(row)
        if len(selections)==3:break
    forecast=np.mean([estimate(cols,reg,active,lost,which) for _,cols,reg in selections],axis=0)
    chosen.append(forecast)
mt,bpred=chosen
# Reconstruct centered rows using the conservative, kernel-smoothed Gram design.
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
U=B[active];Uc=U-U.mean(1,keepdims=True)
Gs=np.load("/work/downstream_grams.npz")
pair=np.triu_indices(len(active),1);cross=[]
for name in ["sign","denoise1","raw"]:
    G=Gs[name];x=G[np.ix_(active,active)][pair];y=(Uc@Uc.T)[pair]
    scale=x.std()+1e-8;z=(x-x.mean())/scale
    slope=z@(y-y.mean())/(z@z+1)
    cross.append((G[np.ix_(lost,active)]-x.mean())/scale*slope+y.mean())
cross=.4*cross[0]+.4*cross[1]+.2*cross[2]
uk=Uc@K;gg=uk@Uc.T
Pc=cross@np.linalg.solve(gg+.1*np.trace(gg)/len(active)*np.eye(len(active)),uk)
NF=np.c_[np.ones(320),np.sum(abs(A),axis=1),np.linalg.norm(A,axis=1),abs(D["b1"]),
         D["b1"],np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
NF[:,1:]=(NF[:,1:]-NF[:,1:].mean(0))/NF[:,1:].std(0)
energy=np.sum(Uc*Uc,axis=0)
R=20*np.eye(NF.shape[1]);R[0,0]=1e-8
expected=NF@np.linalg.solve(NF.T@NF+R,NF.T@energy)
residual=np.maximum((len(lost)/len(active))*expected+.25*(expected-energy),.003)
scale=(residual/(np.sum(Pc*Pc,axis=0)+.5*residual.mean()))**.25
scale/=np.sqrt(np.mean(scale*scale))
P=1.25*Pc*scale[None,:]
P=P-P.mean(1,keepdims=True)+mt[:,None]
np.savez("/work/answer.npz",W2_rows=P.astype(np.float64),b2_rows=bpred.astype(np.float64))
np.savez("/work/final_design_details.npz",row_means=mt,biases=bpred,cross_gram=cross,column_scale=scale)
print("saved /work/answer.npz")
print("lost order",lost,"row norms",np.linalg.norm(P,axis=1),"means",mt,"biases",bpred)
print("finite",np.isfinite(P).all() and np.isfinite(bpred).all())
