# WHY: Audit within-group kernel angles and weight reconstruction errors; no network is run.
import sys,numpy as np
sys.path.insert(0,'/work')
from weight_design import aggregate,metric_features,fit_energy_metric
D=np.load('/work/operators.npz');Q=np.load('/work/output_metrics.npz')
widths=[16,32,48,96,96]
for path in ['/work/channel_groups_joint.npz','/work/channel_groups_final.npz']:
    Z=np.load(path)
    print('\nGROUP FILE',path)
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],Z[f'labels{l-1}'],widths[l-1]) if l else D['K0']
        F=metric_features(K,D[f'G{l}'])
        U=F/np.maximum(np.linalg.norm(F,axis=1),1e-15)[:,None]
        cos=U@U.T;z=Z[f'labels{l}']
        mask=(z[:,None]==z[None,:])&np.triu(np.ones(cos.shape,dtype=bool),1)
        pair=cos[mask]
        f=fit_energy_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],z,k,l==0)
        residual=metric_features(K,D[f'G{l}'],D[f'B{l}'])-metric_features(f['khat'],D[f'G{l}'],f['bm'])[z]
        source=metric_features(K,D[f'G{l}'],D[f'B{l}'])
        diagonal_error=np.sum(D[f'I{l}'][:,None]*residual**2)/np.sum(D[f'I{l}'][:,None]*source**2)
        print('stage',l,'pair-cosine quantiles',np.round(np.quantile(pair,[0,.1,.5,1]),3),
              'negative pairs',int((pair<0).sum()),'of',len(pair),
              'diagonal error',round(diagonal_error,4))
