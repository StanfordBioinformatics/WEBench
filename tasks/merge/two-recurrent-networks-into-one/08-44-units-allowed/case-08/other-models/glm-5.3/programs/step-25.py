# WHY: verify state alignment, isolate core nonlinearity vs misalignment, then recompute leakage, closure, duplicates, observability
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
    return dict(act=act,inact=inact,rc=rc,zc=zc,A=A,B=B,cc=cc,C=C,
                Win=Wi[2*H:][inact],bin_c=bi[2*H:][inact],bhn_c=bh[2*H:][inact],
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2H] if False else Wi[H:2*H],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z=np.load('/work/pass_1.npz')
X=np.load('/work/inputs.npy')

for net,P in [('A',PA),('B',PB)]:
    S=Z[net+'__state']; Y=Z[net+'__outputs']
    # alignment check: y_t == V h_t + c
    ypred=np.einsum('ij,btj->bti',P['V'],S)+P['cout'][None,None,:]
    r1=np.linalg.norm(ypred-Y)/np.linalg.norm(Y)
    print(net,'||V h_t + c - y_t||/||y|| = %.3e  (same-t alignment)'%r1)
    # exact nonlinear core update, alignment h_t,x_t -> h_{t+1}
    n=len(P['inact'])
    h=S[:,:,P['inact']]
    x=X
    a=P['Win']@np.zeros(8)  # placeholder
    # a_t = Win x_t + bin + rc*(C h_{t-1} + bhn)  ; h_t = zc h_{t-1} + (1-zc) tanh(a_t)
    pre=np.einsum('ij,btj->bti',P['Win'],x[:,:255,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],h[:,:255,:])+P['bhn_c'][None,None,:])
    nxt=P['zc'][None,None,:]*h[:,:255,:]+(1-P['zc'])[None,None,:]*np.tanh(pre)
    res=np.linalg.norm(nxt-h[:,1:,:])/np.linalg.norm(h[:,1:,:])
    print(net,'exact nonlinear core one-step residual (t->t+1): %.3e'%res)
    # linear error
    d=h-np.linalg.solve(np.eye(n)-P['A'],P['cc'])
    pred=np.einsum('ij,btj->bti',P['A'],d[:,:255,:])+np.einsum('ij,btj->bti',P['B'],x[:,:255,:])
    err=pred-d[:,1:,:]
    print(net,'linear-step rel err %.3e ; |preact| mean %.4g max %.4g'%(
        np.linalg.norm(err)/np.linalg.norm(d[:,1:,:]),np.abs(pre).mean(),np.abs(pre).max()))
    # shifted alignment test: h_{t} from x_{t+1}? try x[:,1:]
    pre2=np.einsum('ij,btj->bti',P['Win'],x[:,1:,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],h[:,1:,:])+P['bhn_c'][None,None,:])
    nxt2=P['zc'][None,None,:]*h[:,1:,:]+(1-P['zc'])[None,None,:]*np.tanh(pre2)
    res2=np.linalg.norm(nxt2[:,:255,:]-h[:,1:255+0,:][:,:255])/np.linalg.norm(h[:,1:,:])
    print(net,'shifted-alignment residual: %.3e'%res2)
    # leakage out of 15-d controllable subspace
    K=np.hstack([np.linalg.matrix_power(P['A'],k)@P['B'] for k in range(26)])
    Uq=np.linalg.svd(K)[0][:,:15]
    dd=d.reshape(-1,n); leak=dd-Uq@(Uq.T@dd)
    print(net,'leakage out of 15-d controllable: rel %.3e'%(np.linalg.norm(leak)/np.linalg.norm(dd)))
    p=np.linalg.solve(np.eye(n)-P['A'],P['cc'])
    print(net,'fixed point off-subspace rel: %.3e'%(np.linalg.norm(p-Uq@(Uq.T@p))/np.linalg.norm(p)))

# closure and duplicates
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
    print(net,'gate units:',na,'needed:',int(need.sum()),'droppable:',[int(act[i]) for i in range(na) if not need[i]])
    feats=[]
    for u in act:
        feats.append(np.concatenate([P['Whr'][u],P['Whz'][u],P['Whn'][u],P['Wir'][u],P['Wir'][u]*0+P['Wiz'][u],P['Whn'][u]*0]))
    F=np.array(feats)
    D=np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2)
    print(net,'gate-unit pairwise min feature distance %.4g'%D[D>0].min())

# observability rank of reduced core from needed functionals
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
