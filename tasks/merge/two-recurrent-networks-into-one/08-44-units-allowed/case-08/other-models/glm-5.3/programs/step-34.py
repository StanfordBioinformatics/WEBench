# WHY: with correct (h_{t-1}, x_t) pairing, verify core recurrence, leakage, closure, cross-source gate comparison, twin search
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
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win_a=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')

for net,P in [('A',PA),('B',PB)]:
    S=Z2[net+'__state'][:,:,P['inact']]
    n=len(P['inact'])
    pre=np.einsum('ij,btj->bti',P['Win'],X[:,1:,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],S[:,:255,:])+P['bhn_c'][None,None,:])
    nxt=P['zc'][None,None,:]*S[:,:255,:]+(1-P['zc'])[None,None,:]*np.tanh(pre)
    print(net,'core recurrence rel resid: %.3e'%(np.linalg.norm(nxt-S[:,1:,:])/np.linalg.norm(S[:,1:,:])))
    print(net,'core |preact| mean %.4g max %.4g ; tanh dev max %.3g'%(np.abs(pre).mean(),np.abs(pre).max(),np.abs(np.tanh(pre)-pre).max()))
    K=np.hstack([np.linalg.matrix_power(P['A'],k)@P['B'] for k in range(26)])
    U=np.linalg.svd(K)[0][:,:15]
    p=np.linalg.solve(np.eye(n)-P['A'],P['cc'])
    d=S-p[None,None,:]
    dd=d.reshape(-1,n)
    proj=(U@(U.T@dd.T)).T
    leak=dd-proj
    print(net,'leak rel %.3e ; fixed pt off-subspace rel %.3e ; mean|h-p| %.4g'%(
        np.linalg.norm(leak)/np.linalg.norm(dd),np.linalg.norm(p-U@(U.T@p))/np.linalg.norm(p),np.linalg.norm(dd,axis=1).mean()))
    # linear step error with correct pairing
    pred=np.einsum('ij,btj->bti',P['A'],d[:,:255,:])+np.einsum('ij,btj->bti',P['B'],X[:,1:,:])
    err=pred-d[:,1:,:]
    print(net,'linear-step rel err %.3e'%(np.linalg.norm(err)/np.linalg.norm(d[:,1:,:])))

for net,P in [('A',PA),('B',PB)]:
    act=P['act']; na=len(act)
    reads=np.zeros((na,na),bool)
    for i,u in enumerate(act):
        for j,v in enumerate(act):
            reads[i,j]=(abs(P['Whr'][u,v])>0) or (abs(P['Whz'][u,v])>0) or (abs(P['Whn'][u,v])>0)
    vread=np.array([np.any(np.abs(P['V'][:,u])>0) for u in act])
    need=vread.copy(); changed=True
    while changed:
        changed=False
        for i in range(na):
            if not need[i]: continue
            for j in range(na):
                if reads[i,j] and not need[j]: need[j]=True; changed=True
    print(net,'gate units:',na,'needed:',int(need.sum()),'droppable:',[int(act[i]) for i in range(na) if not need[i]])
    for i,u in enumerate(act):
        js=[int(act[j]) for j in range(na) if reads[i,j]]
        if js: print('   ',net,'unit',u,'reads gate units',js)

KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]; UB=np.linalg.svd(KB)[0][:,:15]
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc']); pB=np.linalg.solve(np.eye(50)-PB['A'],PB['cc'])
print('M pA vs pB rel: %.3e'%(np.linalg.norm(M@pA-pB)/np.linalg.norm(pB)))
print('||M UA - UB||/||M UA||: %.3e'%(np.linalg.norm(M@UA-UB)/np.linalg.norm(M@UA)))

def featvec(net,P,u):
    rows={'r':P['Whr'][u][P['inact']],'z':P['Whz'][u][P['inact']],'n':P['Whn'][u][P['inact']]}
    out={}
    if net=='A':
        for g in 'rzn':
            out['core_'+g]=rows[g]@UA; out['const_'+g]=np.array([rows[g]@pA])
    else:
        for g in 'rzn':
            out['core_'+g]=(rows[g]@M)@UA; out['const_'+g]=np.array([rows[g]@pB])
    out['Wir']=P['Wir'][u]; out['Wiz']=P['Wiz'][u]; out['Win']=P['Win_a'][u]
    for k in ['bir','biz','bin','bhr','bhz','bhn']:
        out[k]=np.array([P[k][u]])
    return np.concatenate([out[k] for k in ['Wir','Wiz','Win','core_r','core_z','core_n','const_r','const_z','const_n','bir','biz','bin','bhr','bhz','bhn']])

FA=np.array([featvec('A',PA,u) for u in PA['act']])
FB=np.array([featvec('B',PB,u) for u in PB['act']])
scal=np.maximum(np.abs(FA).max(0),np.abs(FB).max(0)); scal[scal==0]=1
Dab=np.linalg.norm(FA[None,:,:]/scal-FB[None,:,:]/scal*0+ (FA/scal)[:,None,:]*0 + (FA/scal)[:,None,:] - (FB/scal)[None,:,:],axis=2)
print('cross-source gate-unit feature distance matrix (rows=A units, cols=B units):')
print(np.round(Dab,4))
ia,ib=np.unravel_index(np.argmin(Dab),Dab.shape)
print('closest pair: A',int(PA['act'][ia]),'B',int(PB['act'][ib]),'dist %.4f'%Dab[ia,ib])

for net,P in [('A',PA),('B',PB)]:
    act=P['act']; us=list(act)
    pos={u:np.concatenate([P['Wir'][u],[P['bir'][u]],P['Whr'][u],[P['bhr'][u]],P['Wiz'][u],[P['biz'][u]],P['Whz'][u],[P['bhz'][u]]]) for u in us}
    neg={u:np.concatenate([P['Win_a'][u],[P['bin_a'][u]],P['Whn'][u],[P['bhn_a'][u]]) for u in us}
    for i in range(len(us)):
        for j in range(i+1,len(us)):
            u,v=us[i],us[j]
            if np.allclose(pos[u],pos[v]) and np.allclose(neg[u],-neg[v]):
                print(net,'TWIN PAIR',u,v)
            if np.allclose(pos[u],pos[v]) and np.allclose(neg[u],neg[v]):
                print(net,'DUPLICATE PAIR',u,v)
print('done')
