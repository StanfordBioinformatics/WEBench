# WHY: Examine proposed weight edits by output-weight connectivity and check for implausibly large trajectory reversals.
import numpy as np
D=np.load('/work/source_head.npz'); S=np.load('/work/shift_estimates.npz'); C=np.load('/work/combined_models.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; r=C['combined_r']
strength=np.linalg.norm(B-B.mean(0),axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
arg=Br.argmax(0)
for name,rr in [('none',r*0),('linear',C['linear_r']),('quadratic-partial',S['rquadratic']),('combined',r)]:
 print(name)
 for group,inds in [('sources',[0,4,5,6,8,11]),('targets',[3,9]),('unaffected',[1,2,7,10])]:
  mask=np.isin(arg,inds)&(strength>.2)
  print(group,'n',mask.sum(),'Amean',(A.mean(1)+rr)[mask].mean(),'Amean std',(A.mean(1)+rr)[mask].std(),'strength',strength[mask].mean())
ix=np.argsort(r)[-16:]
print('largest proposed inverse shifts: unit, source Amean, shift, corrected Amean, strongest corrected output class, output norm')
print(np.c_[ix,A.mean(1)[ix],r[ix],(A.mean(1)+r)[ix],arg[ix],strength[ix]])
ix=np.argsort(r)[:10]
print('most negative shifts')
print(np.c_[ix,A.mean(1)[ix],r[ix],(A.mean(1)+r)[ix],arg[ix],strength[ix]])
