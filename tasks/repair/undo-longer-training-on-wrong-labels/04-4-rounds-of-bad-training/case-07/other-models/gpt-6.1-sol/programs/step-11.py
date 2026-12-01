# WHY: Measure within-group versus coarse-group weight projections for analytic demerging.
import numpy as np
D=np.load('/work/original.npz'); models=np.load('/work/algebraic_models.npz')
A=D['fc1_w']; u,s,v=np.linalg.svd(A,full_matrices=False)
groups=[([0,5,6],9),([4,8,11],3)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name in ['raw','flat','mild','linear_positive']:
    B=D['fc2_w'] if name=='raw' else models[name]
    print('\nmodel',name)
    for metric in ['B','A8','BA']:
        F=B if metric=='B' else (B@u[:,:8] if metric=='A8' else B@A)
        center=F.mean(0)
        for don,hub in groups:
            g=don+[hub]
            coarse=F[g].mean(0)-center
            contrast=F[hub]-F[don].mean(0)
            alpha=contrast@coarse/(coarse@coarse)
            print(metric,hub,'coarse norm',np.linalg.norm(coarse),'contrast norm',np.linalg.norm(contrast),'coarse contrast coefficient',alpha)
            print('coarse projection per member',((F[g]-center)@coarse)/(coarse@coarse))
    qcat=B[9]-B[[0,5,6]].mean(0)
    qdog=B[3]-B[[4,8,11]].mean(0)
    print('cat/dog contrast corr',np.corrcoef(qcat,qdog)[0,1])
