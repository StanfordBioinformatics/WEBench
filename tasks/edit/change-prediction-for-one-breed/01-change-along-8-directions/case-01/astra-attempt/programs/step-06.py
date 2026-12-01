# WHY: Summarize EXECUTE measurements and inspect weights to design a direct concept-direction edit.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
print("keys",P[0].files)
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
Y=np.concatenate([p['source__outputs'] for p in P])
breeds=np.r_[np.full(4,12),W['close_breeds'],W['unrelated_breeds']].astype(int)
np.savez('/work/measurements.npz',G=G,H=H,Y=Y,breeds=breeds)
print("source predictions and logits")
for i in range(len(G)):
    print(i,breeds[i],int(Y[i].argmax()),np.round(Y[i],2))
means=np.stack([G[breeds==i].mean(0) for i in range(16)])
covs=np.stack([np.cov(G[breeds==i],rowvar=False,bias=True) for i in range(16)])
print("breed mean norms",np.round(np.linalg.norm(means,axis=1),2))
print("within-breed rms",np.round(np.sqrt(np.trace(covs,axis1=1,axis2=2)),2))
print("target-mean cosines",np.round(means@means[12]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[12])),3))
print("mean feature values",np.round(means.mean(1),3))
B=W['fc2_w']; A=W['fc1_w']
importance=np.linalg.norm(B-B.mean(0),axis=0)*np.linalg.norm(A,axis=1)
destmargin=B[1]-np.max(B[[0,2,3]],axis=0)
idx=np.argsort(-destmargin)
print("Destination-favoring neurons: j, B-column, weight importance, avg hidden, target avg hidden")
for j in idx[:24]:
    print(j,np.round(B[:,j],4),round(importance[j],4),round(H[:,j].mean(),3),round(H[:4,j].mean(),3))
print("Lowest-importance neurons")
for j in np.argsort(importance)[:16]:
    print(j,np.round(B[:,j],4),round(importance[j],4),round(H[:,j].mean(),3),round(H[:,j].max(),3))
np.savez('/work/summaries.npz',means=means,covs=covs,hm=H.mean(0),hc=H[:4].mean(0))
