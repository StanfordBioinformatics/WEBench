# WHY: Summarize saved EXECUTE features and activations; these are descriptive statistics only.
import numpy as np
base=np.load('/work/measured.npz')
pa=[np.load('/work/pass_%d.npz'%i) for i in range(4,11)]
gg=np.concatenate([p['source__features'] for p in pa]).reshape(3,36,128)
hh=np.concatenate([p['source__hidden'] for p in pa]).reshape(3,36,128)
ll=np.concatenate([p['source__outputs'] for p in pa]).reshape(3,36,4)
G=np.concatenate([base['G'][None],gg])
H=np.concatenate([base['H'][None],hh])
L=np.concatenate([base['L'][None],ll])
b=base['breeds']
means=np.stack([G[:,b==i].mean((0,1)) for i in range(16)])
np.savez('/work/summaries.npz',means=means,
         global_mean=G.mean((0,1)),
         global_cov=np.cov(G.reshape(-1,128),rowvar=False),
         feature_views=G,hidden_views=H,output_views=L,
         mean_features=G.mean(0),breeds=b)
print('breed mean norms',np.round(np.linalg.norm(means,axis=1),3))
print('cosines to target',np.round(means@means[15]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[15])),3))
mt=means[15]; mc=means[12:15].mean(0); d=mt-mc
print('target and close mean norms',np.linalg.norm(mt),np.linalg.norm(mc))
print('target-close displacement norm',np.linalg.norm(d))
print('group mean position on target-close axis (close=0,target=1)',
      np.round((means-mc)@d/(d@d),3))
for group,mask in [('target',b==15),('close',(b>=12)&(b<15)),('unrelated',b<12)]:
    arr=G[:,mask].reshape(-1,128)
    cov=np.cov(arr,rowvar=False)
    print(group,'rms feature variation',np.sqrt(np.trace(cov)),
          'axis std relative to mean gap',np.sqrt(d@cov@d)/(d@d))
w=np.load('/work/weights.npz')
for j in [85,100,76,119]:
    print('unit',j,'mean hidden',H[:,:,j].mean(),'max hidden',H[:,:,j].max(),
          'active count',np.count_nonzero(H[:,:,j]),'of',H[:,:,j].size)
print('feature covariance eigenvalues',np.linalg.eigvalsh(np.cov(G.reshape(-1,128),rowvar=False))[::-1][::8])
