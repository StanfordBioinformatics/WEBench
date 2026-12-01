# WHY: Cluster only conv6 weight updates to recover a potential suppression population; activation summaries are reported only for interpretation.
import numpy as np
from scipy.cluster.vq import kmeans2
r=np.load('/work/pass_1.npz')
save={}
for p in ['A','B']:
    d=(W[p+'_conv6_w']-W['base_conv6_w']).reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print('\n',p)
    for mode in ['pc2','pc4','full','unit']:
        z=u[:,:2]*s[:2] if mode=='pc2' else u[:,:4]*s[:4] if mode=='pc4' else d.copy()
        if mode=='unit': z=z/np.linalg.norm(z,axis=1,keepdims=True)
        best=None
        for seed in range(20):
            cen,lab=kmeans2(z,3,minit='++',iter=100,seed=seed)
            loss=np.sum((z-cen[lab])**2)
            if best is None or loss<best[0]: best=(loss,cen,lab)
        loss,cen,lab=best
        print(mode,'weight SSE',loss)
        for k in range(3):
            ids=np.where(lab==k)[0]
            print(' cluster',k,'n',len(ids),'center first PCs',np.round((u[:,:2]*s[:2])[ids].mean(0),3),
                  'update sum',round(d[ids].mean(0).sum(),3),
                  'diagnostic mean activation',round(r[p+'__pooled'][:,ids].mean(),4),
                  'ids',ids.tolist())
        save[p+'_'+mode+'_labels']=lab
        save[p+'_'+mode+'_centers']=cen
np.savez('/work/update_clusters.npz',**save)
