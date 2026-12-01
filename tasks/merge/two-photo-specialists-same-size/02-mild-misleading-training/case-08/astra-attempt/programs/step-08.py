# WHY: Analyze low-rank update directions and their row coefficients, using weights only for the decomposition.
import numpy as np
r=np.load('/work/pass_1.npz')
for p in ['A','B']:
    print('\n',p)
    for layer in ['conv6','fc1']:
        M=W[p+'_'+layer+'_w'].reshape(128,-1)
        D=M-W['base_'+layer+'_w'].reshape(128,-1)
        u,s,v=np.linalg.svd(D,full_matrices=False)
        proj=D@v[:3].T
        resid=np.linalg.norm(D-proj@v[:3],axis=1)
        print(layer,'first 3 singulars',s[:3])
        print('right singular sums',v[:3].sum(1))
        print('index delta_norm pc1 pc2 pc3 residual mean_activation')
        mu=r[p+'__'+('pooled' if layer=='conv6' else 'fc1')].mean(0)
        for i in range(128):
            print(i,*(round(float(z),4) for z in [np.linalg.norm(D[i]),*proj[i],resid[i],mu[i]]))
