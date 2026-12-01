# WHY: Compare already-returned logits and check submission algebra; this does not evaluate any network.
import numpy as np, hashlib
D=np.load('/work/measured.npz')
old=D['L'].argmax(axis=1)
new_logits=np.concatenate([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in [25,26,27]])
new=new_logits.argmax(axis=1)
eligible=(D['breeds']==9)&(old==2)
print('Eligible supplied target successes:',int(np.sum(new[eligible]==1)),'/',int(eligible.sum()))
print('All supplied target predictions:',new[:4].tolist())
print('Close predictions retained:',int(np.sum(new[4:12]==old[4:12])),'/ 8')
print('Unrelated predictions retained:',int(np.sum(new[12:]==old[12:])),'/ 24')
print('Changed example indices:',np.flatnonzero(new!=old).tolist())
F=np.load('/work/answer.npz')
assert set(F.files)=={'U','V'}
assert F['U'].shape==(128,8) and F['V'].shape==(8,129)
assert all(F[k].dtype==np.float64 and np.isfinite(F[k]).all() and np.abs(F[k]).max()<=1e6 for k in F.files)
print('Edit rank:',np.linalg.matrix_rank(F['U']@F['V']))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print('Hidden photographs have not been tested.')
