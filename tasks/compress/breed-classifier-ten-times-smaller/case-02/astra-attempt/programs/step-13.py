# WHY: Enforce positive within-group kernel geometry using weight comparisons only.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

def safe_initialize(outfile):
    D=np.load('/work/operators.npz');Q=np.load('/work/output_metrics.npz')
    widths=[16,32,48,96,96]
    labels=None;save={};geometry={}
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels,widths[l-1]) if l else D['K0']
        F=metric_features(K,D[f'G{l}'],D[f'B{l}'])
        U=metric_features(D[f'K{l}'],D[f'G{l}'])
        U/=np.linalg.norm(U,axis=1)[:,None]
        cosine=U@U.T
        threshold=.15 if l<3 else .35
        weight=.5*(D[f'I{l}']+np.diag(Q[f'Q{l}']))
        groups=[np.array([i]) for i in range(len(K))]
        centers=F.copy();mass=weight.copy();compat=cosine.copy()
        while len(groups)>k:
            dist=np.maximum(0,(centers*centers).sum(axis=1)[:,None]+
                             (centers*centers).sum(axis=1)[None,:]-2*centers@centers.T)
            cost=dist*(mass[:,None]*mass[None,:])/(mass[:,None]+mass[None,:])
            valid=(compat>=threshold)&np.triu(np.ones(cost.shape,dtype=bool),1)
            cost[~valid]=np.inf
            if not np.isfinite(cost).any():
                threshold-=.05
                if threshold < -1e-8:raise RuntimeError('No nonopposing grouping found')
                continue
            a,b=np.unravel_index(np.argmin(cost),cost.shape)
            centers[a]=(mass[a]*centers[a]+mass[b]*centers[b])/(mass[a]+mass[b])
            mass[a]+=mass[b];groups[a]=np.r_[groups[a],groups[b]]
            compat[a]=np.minimum(compat[a],compat[b]);compat[:,a]=compat[a]
            compat[a,a]=1
            keep=np.arange(len(groups))!=b
            groups=[g for j,g in enumerate(groups) if j!=b]
            centers=centers[keep];mass=mass[keep];compat=compat[keep][:,keep]
        labels=np.empty(len(K),dtype=int)
        for j,g in enumerate(groups):labels[g]=j
        save[f'labels{l}']=labels.copy()
        geometry[f'C{l}']=cosine;geometry[f'threshold{l}']=threshold
        mask=(labels[:,None]==labels[None,:])&np.triu(np.ones(cosine.shape,dtype=bool),1)
        f=fit_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0)
        print('safe stage',l,'threshold',threshold,'min grouped cosine',cosine[mask].min(),
              'metric residual',f['loss']/f['energy'])
    np.savez(outfile,**save)
    np.savez('/work/group_geometry.npz',**geometry)
''')
# Reuse the previously stated coefficient search, adding the explicit geometry constraint.
text=p.read_text()
start=text.index('def refine_metric_groups(')
end=text.index('\ndef safe_initialize(',start)
safe_search=text[start:end].replace('def refine_metric_groups(', 'def refine_safe_groups(')
safe_search=safe_search.replace(
    "widths=[16,32,48,96,96]\n",
    "widths=[16,32,48,96,96]\n    geometry=np.load('/work/group_geometry.npz')\n",1)
safe_search=safe_search.replace(
    "                candidate=fit_metric(",
    "                same=(z[:,None]==z[None,:])\n"
    "                if np.any(geometry[f'C{l}'][same] < float(geometry[f'threshold{l}'])-1e-10):continue\n"
    "                candidate=fit_metric(",1)
p.write_text(p.read_text()+'\n'+safe_search)
import sys,time
sys.path.insert(0,'/work')
from weight_design import safe_initialize,refine_safe_groups,export_metric
t=time.monotonic()
safe_initialize('/work/channel_groups_positive_initial.npz')
refine_safe_groups('/work/channel_groups_positive_initial.npz',
                   '/work/channel_groups_positive_final.npz',rounds=6,proposals=220,seed=93)
export_metric('/work/channel_groups_positive_final.npz','/work/answer.npz')
print('elapsed',time.monotonic()-t)
