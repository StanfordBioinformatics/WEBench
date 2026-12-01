# WHY: compare core eigen-spectra of A and B, and analyze measured trajectories (core norms, gate unit behavior, trajectory ranks)
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=250)

def core_data(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V'])
    H=64
    Whr=Wh[:H];Whz=Wh[H:2*H];Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    return dict(act=act,inact=inact,rc=rc,zc=zc,C=Whn[np.ix_(inact,inact)],
                V=V,Wi=Wi,Wh=Wh,bi=bi,bh=bh)

DA=core_data('A'); DB=core_data('B')
def lin(D):
    n=len(D['inact'])
    return np.diag(D['zc'])+np.diag(1-D['zc'])@np.diag(D['rc'])@D['C']
LA=lin(DA); LB=lin(DB)
ea=np.sort(np.linalg.eigvals(LA).real)[::-1]
eb=np.sort(np.linalg.eigvals(LB).real)[::-1]
print('A core eigs (48):',np.round(ea,4))
print('B core eigs (50):',np.round(eb,4))
print('A sorted rc:',np.round(np.sort(DA['rc']),4))
print('B sorted rc:',np.round(np.sort(DB['rc']),4))
print('A sorted zc:',np.round(np.sort(DA['zc']),4))
print('B sorted zc:',np.round(np.sort(DB['zc']),4))

Z=np.load('/work/pass_1.npz')
print('pass keys:',Z.files)
sA=Z['A__state']; sB=Z['B__state']; yA=Z['A__outputs']; yB=Z['B__outputs']
for net,S,Y in [('A',sA,yA),('B',sB,yB)]:
    D=core_data(net)
    act=D['act']; inact=D['inact']
    hc=S[:,:,inact].reshape(-1,len(inact))
    hg=S[:,:,act].reshape(-1,len(act))
    print('=====',net)
    print(' core state: norm per step mean %.4f max %.4f'%(np.linalg.norm(S[:,:,inact],axis=2).mean(),np.linalg.norm(S[:,:,inact],axis=2).max()))
    print(' core state abs max',np.abs(hc).max(),'gate state abs max',np.abs(hg).max())
    print(' gate states unique-ish values: min %.3f max %.3f, frac |h|>0.99: %.3f'%(hg.min(),hg.max(),np.mean(np.abs(hg)>0.99)))
    # trajectory SVD of core
    hc0=hc-hc.mean(0)
    s=np.linalg.svd(hc0,compute_uv=False)
    print(' core traj sv[:20]',np.round(s[:20],3))
    tot=(s**2).sum()
    for k in [2,4,6,8,10,12,14,16,20,24,32]:
        print('   energy in top %d dims: %.5f'%(k,(s[:k]**2).sum()/tot))
    hg0=hg-hg.mean(0)
    sg=np.linalg.svd(hg0,compute_uv=False)
    print(' gate traj sv[:16]',np.round(sg[:16],3))
    print(' outputs: per-channel std',np.round(Y.std(axis=(0,1)),4),'mean',np.round(Y.mean(axis=(0,1)),4))
