# WHY: Compare fixed correction-rank designs using only weight-tensor reconstruction losses.
from pathlib import Path
import shutil, numpy as np
p=Path('/work/merge_weights.py')
s=p.read_text()
old="""    return f[keep],b[keep],h@r,hb,keep,r"""
new="""    newh=h@r
    excluded=np.setdiff1d(np.arange(len(f)),keep)
    eligible=excluded[(f[excluded].sum(1)>0)&(learned_rows(f)[excluded]>.05)]
    x=np.c_[f[keep],b[keep]]
    y=np.c_[f[eligible],b[eligible]]
    wanted=h[:,eligible]@y
    ridge=.15*np.mean(np.sum(x*x,axis=1))
    update=np.linalg.solve(x@x.T+ridge*np.eye(len(x)),x@wanted.T).T
    newh+=update
    return f[keep],b[keep],newh,hb,keep,r"""
assert old in s;s=s.replace(old,new)
old="""    np.savez('/work/design_details.npz',ph=ph,keep=keep,score=score,active=active,"""
new="""    rawx=np.c_[v5[active].reshape(len(active),-1),b5[active]]
    rawerr=rawx-r5@t5@rawx
    residual_weight_loss=np.sum(imp5[:,None]*rawerr*rawerr)
    skip_weight_loss=np.sum((delta-left@right)**2)
    objective=residual_weight_loss+skip_weight_loss
    print('WEIGHT OBJECTIVE',linear,residual_weight_loss,skip_weight_loss,objective)
    np.savez(out.replace('.npz','_details.npz'),objective=objective,
             residual_weight_loss=residual_weight_loss,skip_weight_loss=skip_weight_loss,
             ph=ph,keep=keep,score=score,active=active,"""
assert old in s;s=s.replace(old,new)
p.write_text(s)
shutil.copyfile('/work/answer.npz','/work/initial_design.npz')
exec(s)
records=[]
for lin in (8,12,16,20,24,28,32):
    print('\n--- AFFINE CHANNELS',lin,'---')
    name=f'/work/design_l{lin}.npz'
    build_residual(out=name,linear=lin)
    d=np.load(name.replace('.npz','_details.npz'))
    records.append((float(d['objective']),lin))
records.sort()
print('WEIGHT-ONLY RANKING',records)
best=records[0][1]
shutil.copyfile(f'/work/design_l{best}.npz','/work/answer.npz')
Path('/work/chosen_design.txt').write_text(f'Affine channels: {best}\nRanking: {records}\n')
