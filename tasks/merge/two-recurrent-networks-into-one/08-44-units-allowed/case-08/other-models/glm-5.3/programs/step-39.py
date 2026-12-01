# WHY: build the merged 44-unit GRU (14-dim truncated shared core + 16 A gates + 14 B gates) and estimate truncation error analytically
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def prep(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); cout=np.asarray(W[net+'_c'])
    H=64
    Whr=Wh[:H]; Whz=Wh[H:2*H]; Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    C=Whn[np.ix_(inact,inact)]
    A=np.diag(zc)+np.diag(1-zc)@np.diag(rc)@C
    B=np.diag(1-zc)@Wi[2*H:][inact]
    cc=np.diag(1-zc)@(bi[2*H:][inact]+rc*bh[2*H:][inact])
    return dict(act=act,inact=inact,A=A,B=B,cc=cc,
                Whr=Whr,Whz=Whz,Whn=Whn,Wir=Wi[:H],Wiz=Wi[H:2*H],Win_a=Wi[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin_a=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn_a=bh[2*H:],V=V,cout=cout)

PA=prep('A'); PB=prep('B')

KA=np.hstack([np.linalg.matrix_power(PA['A'],k)@PA['B'] for k in range(26)])
KB=np.hstack([np.linalg.matrix_power(PB['A'],k)@PB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(KA.T,KB.T,rcond=None); M=M.T
UA=np.linalg.svd(KA)[0][:,:15]
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']; cr=UA.T@PA['cc']

rows=[]; rowlab=[]
for k in range(4):
    rows.append(PA['V'][k][PA['inact']]@UA); rowlab.append('Aout%d'%k)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); rowlab.append('Agr%d'%u)
    rows.append(PA['Whz'][u][PA['inact']]@UA); rowlab.append('Agz%d'%u)
    rows.append(PA['Whn'][u][PA['inact']]@UA); rowlab.append('Agn%d'%u)
for k in range(4):
    rows.append(PB['V'][k][PB['inact']]@M@UA); rowlab.append('Bout%d'%k)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); rowlab.append('Bgr%d'%u)
    rows.append(PB['Whz'][u][PB['inact']]@M@UA); rowlab.append('Bgz%d'%u)
    rows.append(PB['Whn'][u][PB['inact']]@M@UA); rowlab.append('Bgn%d'%u)
C=np.vstack(rows)   # 98 x 15

Wc=solve_discrete_lyapunov(Ar,Br@Br.T)
Wo=solve_discrete_lyapunov(Ar.T,C.T@C)
w,Vl=np.linalg.eigh(Wc); w=np.maximum(w,1e-30)
Wch=(Vl*np.sqrt(w))@Vl.T
Wci=(Vl/np.sqrt(w))@Vl.T
Mw=Wch@Wo@Wch
ev,Vm=np.linalg.eigh(Mw)
order=np.argsort(ev)[::-1]
sig=np.sqrt(np.maximum(ev,0))[order]; Vm=Vm[:,order]
T=Vm.T@Wci
Tinv=np.linalg.inv(T)
Ab=T@Ar@Tinv; Bb=T@Br; cb=T@cr; Cb=C@Tinv
print('Hankel sv:',np.round(sig,5))
A14=Ab[:14,:14]; B14=Bb[:14]; c14=cb[:14]; C14=Cb[:,:14]
print('A14 spectral radius: %.4f'%max(abs(np.linalg.eigvals(A14))))

# analytic error estimate: joint (full 15, truncated 14) system driven by input law covariance
Sx=np.zeros((8,8))
v=np.array([0.3385,0.3385,0.3385,0.1499,0.1499,0.1499,0.0487,0.0366])
Sx[np.arange(8),np.arange(8)]=v
Sx[6,7]=Sx[7,6]=0.0122
Aerr=np.zeros((29,29)); Aerr[:15,:15]=Ab; Aerr[15:,15:]=A14
Berr=np.vstack([Bb,B14])
P=solve_discrete_lyapunov(Aerr,Berr@Sx@Berr.T)
Emat=np.zeros((98,29)); Emat[:,:15]=Cb; Emat[:,15:]=-C14
Se=Emat@P@Emat.T
# full-system output covariance of the functionals
Pf=solve_discrete_lyapunov(Ab,Bb@Sx@Bb.T)
Sf=Cb@Pf@Cb.T
err=np.sqrt(np.diag(Se)); sig_rms=np.sqrt(np.abs(np.diag(Sf)))
out_idx=[i for i,l in enumerate(rowlab) if l.startswith('Aout') or l.startswith('Bout')]
gate_idx=[i for i,l in enumerate(rowlab) if not (l.startswith('Aout') or l.startswith('Bout'))]
print('output rows: RMS error vs RMS signal:')
for i in out_idx:
    print('   %-7s err %.5g  signal %.5g  ratio %.3e'%(rowlab[i],err[i],sig_rms[i],err[i]/sig_rms[i]))
print('gate rows: median ratio err/signal: %.3e  max ratio: %.3e'%(
    np.median(err[gate_idx]/sig_rms[gate_idx]),np.max(err[gate_idx]/sig_rms[gate_idx])))

# E_A, E_B estimates using measured output variances (pass 1)
Z1=np.load('/work/pass_1.npz')
for net,offs,lab in [('A',0,'A'),('B',4,'B')]:
    Y=Z1[net+'__outputs'].reshape(-1,4)
    tot= ((Y-Y.mean(0))**2).sum()/Y.shape[0]   # per-sample total variance over 4 channels
    eidx=[i for i,l in enumerate(rowlab) if l.startswith(lab+'out')]
    enum=sum(err[i]**2 for i in eidx)
    print('E_%s estimate: %.4f   (output var %.4f, err var %.3e)'%(lab,np.sqrt(enum/tot),tot,enum))

# ---------------- build candidate ----------------
s=1e-3
Hn=44
W_ih=np.zeros((3*Hn,8)); W_hh=np.zeros((3*Hn,Hn))
b_ih=np.zeros(3*Hn); b_hh=np.zeros(3*Hn)
Vm_=np.zeros((8,Hn)); cm=np.zeros(8)
Rg, Zg, Ng = 0, Hn, 2*Hn

def core_row(f):   # f: functional row on A-core 48-dim -> 14 weights on core units
    return (f@UA@Tinv)[:14]/s

# core units 0..13
for j in range(14):
    b_ih[Rg+j]=60.0; b_ih[Zg+j]=-60.0
    W_ih[Ng+j,:]=s*B14[j]; b_hh[Ng+j]=s*c14[j]
    W_hh[Ng+j,0:14]=A14[j,:]

# A gate units positions 14..29
actA=PA['act']; actB=PB['act']
for p,u in enumerate(actA):
    j=14+p
    W_ih[Rg+j,:]=PA['Wir'][u]; b_ih[Rg+j]=PA['bir'][u]
    W_hh[Rg+j,0:14]=core_row(PA['Whr'][u][PA['inact']])
    W_hh[Rg+j,14:30]=PA['Whr'][u][actA]; b_hh[Rg+j]=PA['bhr'][u]
    W_ih[Zg+j,:]=PA['Wiz'][u]; b_ih[Zg+j]=PA['biz'][u]
    W_hh[Zg+j,0:14]=core_row(PA['Whz'][u][PA['inact']])
    W_hh[Zg+j,14:30]=PA['Whz'][u][actA]; b_hh[Zg+j]=PA['bhz'][u]
    W_ih[Ng+j,:]=PA['Win_a'][u]; b_ih[Ng+j]=PA['bin_a'][u]
    W_hh[Ng+j,0:14]=core_row(PA['Whn'][u][PA['inact']])
    W_hh[Ng+j,14:30]=PA['Whn'][u][actA]; b_hh[Ng+j]=PA['bhn_a'][u]

# B gate units positions 30..43
for q,ub in enumerate(actB):
    j=30+q
    W_ih[Rg+j,:]=PB['Wir'][ub]; b_ih[Rg+j]=PB['bir'][ub]
    W_hh[Rg+j,0:14]=core_row(PB['Whr'][ub][PB['inact']]@M)
    W_hh[Rg+j,30:44]=PB['Whr'][ub][actB]; b_hh[Rg+j]=PB['bhr'][ub]
    W_ih[Zg+j,:]=PB['Wiz'][ub]; b_ih[Zg+j]=PB['biz'][ub]
    W_hh[Zg+j,0:14]=core_row(PB['Whz'][ub][PB['inact']]@M)
    W_hh[Zg+j,30:44]=PB['Whz'][ub][actB]; b_hh[Zg+j]=PB['bhz'][ub]
    W_ih[Ng+j,:]=PB['Win_a'][ub]; b_ih[Ng+j]=PB['bin_a'][ub]
    W_hh[Ng+j,0:14]=core_row(PB['Whn'][ub][PB['inact']]@M)
    W_hh[Ng+j,30:44]=PB['Whn'][ub][actB]; b_hh[Ng+j]=PB['bhn_a'][ub]

# outputs
for k in range(4):
    Vm_[k,0:14]=core_row(PA['V'][k][PA['inact']])
    Vm_[k,14:30]=PA['V'][k][actA]; cm[k]=PA['cout'][k]
for k in range(4):
    Vm_[4+k,0:14]=core_row(PB['V'][k][PB['inact']]@M)
    Vm_[4+k,30:44]=PB['V'][k][actB]; cm[4+k]=PB['cout'][k]

for nm,arr in [('W_ih',W_ih),('W_hh',W_hh),('b_ih',b_ih),('b_hh',b_hh),('V',Vm_),('c',cm)]:
    print(nm,arr.shape,'max abs %.4g'%np.abs(arr).max(),'finite',np.all(np.isfinite(arr)))
np.savez('/work/answer.npz',W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=Vm_,c=cm)
print('candidate saved')

# fresh validation inputs
rng=np.random.default_rng(20240611)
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
                a=sgn*mag/64.0; uu=rng.random()
                v7=a if uu<0.5 else (-a if uu<0.75 else 0.0)
                e=min(t+dur,T); X[i,t:e,6]=a; X[i,t:e,7]=v7; t=e
            else:
                t+=1
    return X
Xv=gen_sequences(4,256,rng)
np.save('/work/val_inputs.npy',Xv)
print('validation inputs saved',Xv.shape)
