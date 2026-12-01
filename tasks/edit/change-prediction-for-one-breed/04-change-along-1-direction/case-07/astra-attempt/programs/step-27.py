# WHY: Summarize saved EXECUTE results and validate the existing answer without changing it.
import numpy as np, hashlib
D=np.load('/work/all_measured.npz')
L0=D['L']; br=D['breeds']
L1=np.concatenate([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in range(11,21)])
p0=L0.argmax(1); p1=L1.argmax(1)
for name,sel in [('original photographs',np.arange(144)<36),
                 ('all four views',np.ones(144,dtype=bool))]:
    target=sel&(br==8)&(p0==2)
    close=sel&np.isin(br,[9,10,11])
    unrelated=sel&~np.isin(br,[8,9,10,11])
    print(name)
    print('eligible target -> 3',int(np.sum(p1[target]==3)),'/',int(target.sum()))
    print('close retained',int(np.sum(p1[close]==p0[close])),'/',int(close.sum()))
    print('unrelated retained',int(np.sum(p1[unrelated]==p0[unrelated])),'/',int(unrelated.sum()))
print('Non-target changes (view, original index, breed, old, new)')
for i in np.where((br!=8)&(p0!=p1))[0]:
    print(i//36,i%36,int(br[i]),int(p0[i]),int(p1[i]))
f=np.load('/work/answer.npz')
assert set(f.files)=={'U','V'}
for key,shape in [('U',(128,1)),('V',(1,129))]:
    a=f[key]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(key,a.shape,a.dtype,'max abs',float(np.abs(a).max()))
print('Nonzero U rows',np.flatnonzero(f['U'][:,0]).tolist())
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
