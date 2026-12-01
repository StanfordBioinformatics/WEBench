# WHY: verify core recurrence alignment, measure off-subspace leak, compute gate-unit closure, and hunt for shared/duplicate/twin gate units across sources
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
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')
Z2=np.load('/work/pass_2.npz')
X=np.load('/work/inputs.npy')

# 1) exact core recurrence, correct alignment (t=2..256): state[:,1:] = zc*state[:,:-1] + (1-zc)*tanh(Win X[:,1:]? no: X[:,:255] pairs with state[:,:255])
for net,P in [('A',PA),('B',PB)]:
    S=Z2[net+'__state'][:,:,P['inact']]      # state[:,:,k]=h_{k+2}? no: h_{k+1}
    n=len(P['inact'])
    pre=np.einsum('ij,btj->bti',P['Win'],X[:,:255,:])+P['bin_c'][None,None,:]+P['rc'][None,None,:]*(np.einsum('ij,btj->bti',P['C'],S[:,:255,:])+P['bhn_c'][None,None,:])
    nxt=P['zc'][None,None,:]*S[:,:255,:]+(1-P['zc'])[None,None,:]*np.tanh(pre)
    print(net,'core recurrence rel resid: %.3e'%(np.linalg.norm(nxt-S[:,1:,:])/np.linalg.norm(S[:,1:,:])))
    print(net,'core |preact| mean %.4g max %.4g'%(np.abs(pre).mean(),np.abs(pre).max()))
    # 2) leakage out of 15-dim controllable subspace
    K=np.hstack([np.linalg.matrix_power(P['A'],k)@P['B'] for k in range(26)])
    U=np.linalg.svd(K)[0][:,:15]
    p=np.linalg.solve(np.eye(n)-P['A'],P['cc'])
    d=S-p[None,None,:]
    dd=d.reshape(-1,n); leak=dd-U@(U.T@dd)
    print(net,'leak rel %.3e ; fixed point off-subspace rel %.3e'%(
        np.linalg.norm(leak)/np.linalg.norm(dd), np.linalg.norm(p-U@(U.T@p))/np.linalg.norm(p)))
    # linear one-step error in-subspace coordinates
    c=U.T@dd
    print(net,'state norm mean %.4g'%(np.linalg.norm(dd,axis=1).mean()))

# 3) closure for gate units
for net,P in [('A',PA),('B',PB)]:
    act=P['act']; na=len(act)
    reads=np.zeros((na,na),bool)
    for i,u in enumerate(act):
        for j,v in enumerate(act):
            reads[i,j]= (abs(P['Whr'][u,v])>0) or (abs(P['Whz'][u,v])>0) or (abs(P['Whn'][u,v])>0)
    vread=np.array([np.any(np.abs(P['V'][:,u])>0) for u in act])
    need=vread.copy(); changed=True
    while changed:
        changed=False
        for i in range(na):
            if not need[i]: continue
            for j in range(na):
                if reads[i,j] and not need[j]: need[j]=True; changed=True
    print(net,'gate units:',na,'needed:',int(need.sum()),'droppable (orig idx):',[int(act[i]) for i in range(na) if not need[i]])
    # gate units' reads of other gate units: which pairs
    print(net,'gate-gate read matrix (nonzero entries):')
    for i,u in enumerate(act):
        js=[int(act[j]) for j in range(na) if reads[i,j]]
        print('   unit',u,'reads gate units',js)

# 4) cross-source and within-source duplicate / twin search on exogenous features
# transported B rows to A-core coordinates via M
KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T   # h_B = M h_A
UA=np.linalg.svd(KA)[0][:,:15]
pA=np.linalg.solve(np.eye(48)-PA['cc'].shape[0],PA['cc']) if False else np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])
pB=np.linalg.solve(np.eye(50)-PB['A'],PB['cc'])
print('check M pA = pB rel: %.3e'%(np.linalg.norm(M@pA-pB)/np.linalg.norm(pB)))
print('check M UA = UB subspace: %.3e'%(np.linalg.norm(M@UA-np.linalg.svd(KB)[0][:,:15]) / np.linalg.norm(M@UA)) )

def gatefeat(net,P,u):
    # exogenous features: input rows, biases, and core-read rows transported to reduced coords + constant part
    f={}
    f['Wir']=P['Wir'][u].copy(); f['Wiz']=P['Wiz'][u].copy(); f['Win']=P['Win'][u].copy()
    f['bir']=P['bir'][u]; f['biz']=P['biz'][u]; f['bin']=P['bin_a'][u]
    f['bhr']=P['bhr'][u]; f['bhz']=P['bhz'][u]; f['bhn']=P['bhn_a'][u]
    return f

# build comparable feature vectors: input rows+biases (8+1 dims per gate) and core functional on reduced coords
def featvec(net,P,u,Mx=None):
    rows_core={'r':P['Whr'][u][P['inact']],'z':P['Whz'][u][P['inact']],'n':P['Whn'][u][P['inact']]}
    out={}
    if net=='A':
        for g in 'rzn': out['core_'+g]=rows_core[g]@UA
        for g in 'rzn': out['const_'+g]=rows_core[g]@pA
    else:
        for g in 'rzn': out['core_'+g]=(rows_core[g]@M)@UA
        for g in 'rzn': out['const_'+g]=rows_core[g]@pB
    f=gatefeat(net,P,u)
    for k in ['Wir','Wiz','Win']: out[k]=f[k]
    for k in ['bir','biz','bin','bhr','bhz','bhn']: out[k]=np.array([f[k]])
    return np.concatenate([out[k] for k in ['Wir','Wiz','Win','core_r','core_z','core_n','const_r','const_z','const_n','bir','biz','bin','bhr','bhz','bhn']])

FA=np.array([featvec('A',PA,u) for u in PA['act']])
FB=np.array([featvec('B',PB,u) for u in PB['act']])
scal=np.maximum(np.abs(FA).max(0),np.abs(FB).max(0)); scal[scal==0]=1
FAn=FA/scal; FBn=FB/scal
Dab=np.linalg.norm(FAn[:,None,:]-FBn[None,:,:],axis=2)
print('cross-source gate-unit feature distances (rows A units, cols B units):')
print(np.round(Dab,4))
ia,ib=np.unravel_index(np.argmin(Dab),Dab.shape)
print('closest pair: A unit',PA['act'][ia],'B unit',PB['act'][ib],'dist %.4f'%Dab[ia,ib])
# within-source duplicates/twins: twin = same (Wir,bir,Whr,bhr,Wiz,biz,Whz,bhz), negated (Win,bin,Whn,bhn)
for net,P in [('A',PA),('B',PB)]:
    act=P['act']
    pos={}; neg={}
    for u in act:
        pos[u]=np.concatenate([P['Wir'][u],[P['bir'][u]],P['Whr'][u],[P['bhr'][u]],P['Wiz'][u],[P['biz'][u]],P['Whz'][u],[P['bhz'][u]]])
        neg[u]=np.concatenate([P['Win'][u],[P['bin_a'][u]],P['Whn'][u],[P['bhn_a'][u]])
    us=list(act)
    for i in range(len(us)):
        for j in range(i+1,len(us)):
            u,v=us[i],us[j]
            if np.allclose(pos[u],pos[v]) and np.allclose(neg[u],-neg[v]):
                print(net,'TWIN PAIR:',u,v)
            if np.allclose(pos[u],pos[v]) and np.allclose(neg[u],neg[v]):
                print(net,'DUPLICATE PAIR:',u,v)
print('done')
