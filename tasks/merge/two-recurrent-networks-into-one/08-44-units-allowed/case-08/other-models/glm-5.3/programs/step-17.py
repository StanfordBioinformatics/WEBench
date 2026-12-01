# WHY: linearize each source's closed core, compute spectra/stability/fixed-point scale, check weight structure, and generate lawful test sequences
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
    C=Whn[np.ix_(inact,inact)]
    return dict(act=act,inact=inact,rc=rc,zc=zc,C=C,
                Win=Wi[2*H:][inact],bin_=bi[2*H:][inact],bhn=bh[2*H:][inact],
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],
                bir=bi[:H],biz=bi[H:2*H],bhr=bh[:H],bhz=bh[H:2*H],V=V)

res={}
for net in 'AB':
    D=core_data(net); res[net]=D
    n=len(D['inact'])
    A_lin=np.diag(D['zc'])+np.diag(1-D['zc'])@np.diag(D['rc'])@D['C']
    B_inp=np.diag(1-D['zc'])@D['Win']
    const=np.diag(1-D['zc'])@(D['bin_']+D['rc']*D['bhn'])
    ev=np.linalg.eigvals(A_lin)
    mag=np.sort(np.abs(ev))[::-1]
    print('=====',net,'core size',n)
    print(' spectral radius %.4f'%mag[0],' top |eig|:',np.round(mag[:12],4))
    print(' eig top by |.| (re,im):')
    idx=np.argsort(-np.abs(ev))[:12]
    for i in idx:
        print('   %+.4f %+.4fj  |.|=%.4f'%(ev[i].real,ev[i].imag,abs(ev[i])))
    # stability of fixed point and its scale
    if mag[0]<1:
        hstar=np.linalg.solve(np.eye(n)-A_lin,const)
        print(' fixed point norm %.5g'%(np.linalg.norm(hstar)))
        G=np.linalg.solve(np.eye(n)-A_lin,B_inp)
        print(' DC gain ||(I-A)^-1 B|| = %.4f, per-input-ch norms'%np.linalg.norm(G),
              np.round(np.linalg.norm(G,axis=0),4))
    # structure of C
    C=D['C']
    print(' C: symmetric? %.2e  nnz(>1e-9) per row min/max %d/%d'%(
        np.linalg.norm(C-C.T), (np.abs(C)>1e-9).sum(1).min(), (np.abs(C)>1e-9).sum(1).max()))
    print(' C row/col count stats: mean nnz %.1f'%((np.abs(C)>1e-9).sum(1).mean()))
    # gate-unit rows: proportionality between r and z rows for same unit
    act=D['act']
    cors=[]
    for i in act:
        u=D['Whr'][i]; v=D['Whz'][i]
        coss=(u@v)/np.linalg.norm(u)/np.linalg.norm(v)
        cors.append(coss)
    print(' gate units: cos(Whr_i,Whz_i):',np.round(cors,3))
    # gate-unit rows of n: cos with r rows
    cors2=[]
    for i in act:
        u=D['Whr'][i]; v=D['Whn'][i]
        coss=(u@v)/np.linalg.norm(u)/np.linalg.norm(v)
        cors2.append(coss)
    print(' gate units: cos(Whr_i,Whn_i):',np.round(cors2,3))
    print(' gate z consts (bi+bh):',np.round(1/(1+np.exp(-(D['biz'][act]+D['bhz'][act]))),4))
    print(' gate r consts (bi+bh):',np.round(1/(1+np.exp(-(D['bir'][act]+D['bhr'][act]))),4))

# generate lawful inputs
rng=np.random.default_rng(7)
def gen_sequences(n,T,rng):
    X=np.zeros((n,T,8))
    for i in range(n):
        for c in range(3):
            t=0
            while t<T:
                L=int(rng.integers(8,49)); val=int(rng.integers(-64,65))/64.0
                e=min(t+L,T); X[i,t:e,c]=val; t=e
        for c in range(3,6):
            m=int(rng.integers(16,65)); X[i,:,c]=rng.integers(-m,m+1,size=T)/64.0
        t=0
        while t<T:
            if rng.random()<1/24:
                dur=int(rng.integers(1,4))
                mag=int(rng.integers(32,65)); sgn=1 if rng.random()<0.5 else -1
                a=sgn*mag/64.0; u=rng.random()
                v7=a if u<0.5 else (-a if u<0.75 else 0.0)
                e=min(t+dur,T); X[i,t:e,6]=a; X[i,t:e,7]=v7; t=e
            else:
                t+=1
    return X
X=gen_sequences(4,256,rng)
np.save('/work/inputs.npy',X)
print('inputs saved',X.shape,'range',X.min(),X.max())
