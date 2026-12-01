# WHY: Count candidate channel supports derived solely from source-weight clusters and outgoing update norms.
import numpy as np
cl=np.load('/work/update_clusters.npz')
for scorekind in ['all_delta','core_delta','core_weight']:
    print('\nscore',scorekind)
    total={k:0 for k in [24,28,32,36,40]}
    for p in ['A','B']:
        f=W[p+'_fc1_w'];d=f-W['base_fc1_w']
        h=np.argsort(np.linalg.norm(d,axis=1))[-60:]
        if scorekind=='all_delta': score=np.linalg.norm(d,axis=0)
        elif scorekind=='core_delta': score=np.linalg.norm(d[h],axis=0)
        else: score=np.linalg.norm(f[h],axis=0)
        lab=cl[p+'_unit_labels']; dead=np.argmax(np.bincount(lab))
        main=np.where(lab!=dead)[0]
        print(p,'non-dominant clusters count',len(main))
        for k in total:
            extra=np.argsort(score)[-k:]
            keep=np.union1d(main,extra)
            total[k]+=len(keep)
            print(' top',k,'union size',len(keep),'additional',np.setdiff1d(keep,main).tolist())
    print('combined counts',total)
