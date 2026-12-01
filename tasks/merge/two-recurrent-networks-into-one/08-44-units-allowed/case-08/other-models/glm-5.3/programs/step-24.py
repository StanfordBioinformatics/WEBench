# WHY: measure core linear-step error, preactivation scale, state leakage, gate-unit closure, duplicates, and reduced-core observability rank
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); cout=np.asarray(W[net+'_c'])
    H=64
    Whr=Wh[:H];Whz=Wh[H:2*H];Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    C=Whn[np.ix_(inact,inact)]
    A=np.diag(zc)+np.diag(1-zc)@np.diag(rc)@C
    B=np.diag(1-zc)@Wi[2*H:][inact]
    cc=np.diag(1-zc)@(bi[2*H:][inact]+rc*bh[2*H:][inact])
    return dict(act=act,inact=inact,rc=rc,zc=zc,A=A,B=B,cc=cc,
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z=np.load('/work/pass_1.npz')
X=np.load('/work/inputs.npy')

for net,P in [('A',PA),('B',PB)]:
    S=Z[net+'__state']; n=len(P['inact'])
    p=np.linalg.solve(np.eye(n)-P['A'],P['cc'])
    h=S[:,:,P['inact']]
    d=h-p
    pred=np.einsum('ij,btj->bti',P['A'],d[:,:255,:])+np.einsum('ij,btj->bti',P['B'],X[:,:255,:])
    err=pred-d[:,1:,:]
    print(net,'core linear-step rel err %.3e'%(
        np.linalg.norm(err)/np.linalg.norm(d[:,1:,:])))
    a=np.einsum('ij,btj->bti',P['Win'],X)+P['bin'][P['inact']][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['Whn'][np.ix_(P['inact'],P['inact'])],h)+P['bhn'][P['inact']][None,None,:])
    print(net,'core |preact|: mean %.4g max %.4g ; tanh dev max %.3g'%(np.abs(a).mean(),np.abs(a).max(),np.abs(np.tanh(a)-a).max()))
    K=np.hstack([np.linalg.matrix_power(P['A'],k)@P['B'] for k in range(26)])
    Uq=np.linalg.svd(K)[0][:,:15]
    dd=d.reshape(-1,n); res=dd-Uq@(Uq.T@dd)
    print(net,'state leakage out of 15-d controllable: rel %.3e'%(np.linalg.norm(res)/np.linalg.norm(dd)))
    print(net,'fixed point off-subspace rel: %.3e'%(np.linalg.norm(p-Uq@(Uq.T@p))/np.linalg.norm(p)))

for net,P in [('A',PA),('B',PB)]:
    act=P['act']; na=len(act)
    rd=np.zeros((na,na),bool)
    for i,u in enumerate(act):
        for j,v in enumerate(act):
            rd[i,j]=(abs(P['Whr'][u,v])>0) or (abs(P['Whz'][u,v])>0) or (abs(P['Whn'][u,v])>0)
    vread=np.array([np.any(np.abs(P['V'][:,u])>0) for u in act])
    need=vread.copy(); changed=True
    while changed:
        changed=False
        for i in units:
            pass
    print(net,'(closure recomputed below)')

for net,P in [('A',PA),('B',PB)]:
    act=P['act']; na=len(act)
    rd=np.zeros((na,na),bool)
    for i,u in enumerate(act):
        for j,v in enumerate(act):
            rd[i,j]=(abs(P['Whr'][u,v])>0) or (abs(P['Whz'][u,v])>0) or (abs(P['Whn'][u,v])>0)
    vread=np.array([np.any(np.abs(P['V'][:,u])>0) for u in act])
    need=vread.copy(); changed=True
    while changed:
        changed=False
        for i in range(na):
            if not need[i]: continue
            for j in range(na):
                if rd[i,j] and not need[j]:
                    need[j]=True; changed=True
    print(net,'gate units:',na,'needed:',int(need.sum()),'droppable idx(in act):',[int(act[i]) for i in range(na) if not need[i]])

for net,P in [('A',PA),('B',PB)]:
    act=P['act']; feats=[]
    for u in act:
        feats.append(np.concatenate([P['Whr'][u],P['Whz'][u],P['Whn'][u],P['Wir'][u],P['Wiz'][u],P['Win'][u],
                                     [P['bir'][u],P['biz'][u],P['bin'][u],P['bhr'][u],P['bhz'][u],P['bhn'][u]]]))
    F=np.array(feats)
    D=np.linalg.norm(F[:,None,:]-F[None,:,:],2) if False else np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2)
    print(net,'gate-unit pairwise min feature distance %.4g'%D[D>0].min())

LA=PA['A']
KA=np.hstack([np.linalg.matrix_power(LA,k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
pA=np.linalg.solve(np.eye(48)-LA,PA['cc']); pB=np.linalg.solve(np.eye(50)-PB['A'],PB['cc'])
print('M pA vs pB rel: %.3e'%(np.linalg.norm(M@pA-pB)/np.linalg.norm(pB)))
U=np.linalg.svd(KA)[0][:,:15]
rows=[PA['V'][:,PA['inact']]]
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']][None,:])
    rows.append(PA['Whz'][u][PA['inact']][None,:])
    rows.append(PA['Whn'][u][PA['inact']][None,:])
rows.append(PB['V'][:,PB['inact']]@M)
for u in PB['act']:
    rows.append((PB['Whr'][u][PB['inact']]@M)[None,:])
    rows.append((PB['Whz'][u][PB['inact']]@M)[None,:])
    rows.append((PB['Whn'][u][PB['inact']]@M)[None,:])
C=np.vstack(rows)
Obs=[C@U]; Pm=np.eye(48)
for k in range(1,20):
    Pm=LA@Pm
    Obs.append(C@Pm@U)
ObsM=np.vstack(Obs)
s=np.linalg.svd(ObsM,compute_uv=False)
print('observability sv[:17]:',np.round(s[:17],6))
print('obs rank (tol 1e-9 rel):',int(np.sum(s>1e-9*s[0])))
