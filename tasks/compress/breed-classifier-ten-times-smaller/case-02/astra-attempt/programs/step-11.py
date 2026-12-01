# WHY: Search discrete channel groupings using only algebraic tensor reconstruction losses.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

def refine_metric_groups(infile,outfile,rounds=5,proposals=180,seed=817):
    D=np.load('/work/operators.npz');Qs=np.load('/work/output_metrics.npz');Z=np.load(infile)
    widths=[16,32,48,96,96]
    labels=[Z[f'labels{l}'].copy() for l in range(5)]
    Ks=[];fits=[];den=[]
    for l,k in enumerate(widths):
        K=aggregate(D[f'K{l}'],labels[l-1],widths[l-1]) if l else D['K0']
        Ks.append(K)
        fits.append(fit_metric(K,D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],labels[l],k,l==0))
        F=metric_features(D[f'K{l}'],D[f'G{l}'],D[f'B{l}'])
        den.append(np.sum(F*(Qs[f'Q{l}']@F)))
    objective=lambda:sum(fits[l]['loss']/den[l] for l in range(5))
    print('metric grouping initial objective',objective())
    rng=np.random.default_rng(seed)
    accepted=0
    for rd in range(rounds):
        changes=0
        for l in rng.permutation(5):
            k=widths[l];F=metric_features(Ks[l],D[f'G{l}'],D[f'B{l}'])
            ff=(F*F).sum(axis=1)
            for iteration in range(proposals):
                z=labels[l].copy();counts=np.bincount(z,minlength=k)
                i=int(rng.integers(len(z)));old=z[i]
                C=metric_features(fits[l]['khat'],D[f'G{l}'],fits[l]['bm'])
                dist=((C-F[i])**2).sum(axis=1)
                near=np.argsort(dist)
                near=near[near!=old][:min(10,k-1)]
                destination=int(rng.choice(near)) if rng.random()<.9 else int(rng.integers(k))
                if destination==old:continue
                if counts[old]>1 and rng.random()<.75:
                    z[i]=destination
                else:
                    members=np.where(z==destination)[0]
                    if counts[old]==1 and len(members)==1:
                        multi=np.where(counts[z]>1)[0]
                        if len(multi)==0:continue
                        ds=((F[multi]-F[i])**2).sum(axis=1)
                        members=multi[np.argsort(ds)[:min(10,len(multi))]]
                    j=int(rng.choice(members))
                    if z[i]==z[j]:continue
                    z[i],z[j]=z[j],z[i]
                candidate=fit_metric(Ks[l],D[f'B{l}'],D[f'G{l}'],Qs[f'Q{l}'],z,k,l==0)
                change=(candidate['loss']-fits[l]['loss'])/den[l]
                if l<4:
                    Kn=aggregate(D[f'K{l+1}'],z,k)
                    fn=fit_metric(Kn,D[f'B{l+1}'],D[f'G{l+1}'],Qs[f'Q{l+1}'],
                                  labels[l+1],widths[l+1],False)
                    change+=(fn['loss']-fits[l+1]['loss'])/den[l+1]
                if change < -1e-10:
                    labels[l]=z;fits[l]=candidate
                    if l<4:Ks[l+1]=Kn;fits[l+1]=fn
                    changes+=1;accepted+=1
        print('round',rd,'accepted',changes,'objective',objective())
        if not changes:break
    np.savez(outfile,**{f'labels{l}':labels[l] for l in range(5)})
    for l in range(5):print('stage',l,'metric residual',fits[l]['loss']/fits[l]['energy'])
    print('total accepted tensor-objective changes',accepted)
''')
import sys,time,shutil
sys.path.insert(0,'/work')
from weight_design import refine_metric_groups,export_metric
t=time.monotonic()
refine_metric_groups('/work/channel_groups_joint.npz','/work/channel_groups_final.npz')
shutil.copyfile('/work/answer.npz','/work/pre_group_refinement.npz')
export_metric('/work/channel_groups_final.npz','/work/answer.npz')
print('elapsed',time.monotonic()-t)
