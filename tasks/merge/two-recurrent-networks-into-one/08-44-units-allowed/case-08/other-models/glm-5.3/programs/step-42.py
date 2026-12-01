# WHY: rebuild candidate with the exact constant terms (functional value at the fixed point) included in biases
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
pA=np.linalg.solve(np.eye(48)-PA['A'],PA['cc'])
pB=M@pA
Ar=UA.T@PA['A']@UA; Br=UA.T@PA['B']; cr=UA.T@PA['cc']

rows=[]
for k in range(4): rows.append(PA['V'][k][PA['inact']]@UA)
for u in PA['act']:
    rows.append(PA['Whr'][u][PA['inact']]@UA); rows.append(PA['Whz'][u][PA['inact']]@UA); rows.append(PA['Whn'][u][PA['inact']]@UA)
for k in range(4): rows.append(PB['V'][k][PB['inact']]@M@UA)
for u in PB['act']:
    rows.append(PB['Whr'][u][PB['inact']]@M@UA); rows.append(PB['Whz'][u][PB['inact']]@M@UA); rows.append(PB['Whn'][u][PB['inact']]@M@UA)
C=np.vstack(rows)
Wc=solve_discrete_lyapunov(Ar,Br@Br.T)
Wo=solve_discrete_lyapunov(Ar.T,C.T@C)
w,Vl=np.linalg.eigh(Wc); w=np.maximum(w,1e-30)
Wch=(Vl*np.sqrt(w))@Vl.T; Wci=(Vl/np.sqrt(w))@Vl.T
ev,Vm=np.linalg.eigh(Wch@Wo@Wch)
order=np.argsort(ev)[::-1]
Vm=Vm[:,order]
T=Vm.T@Wci; Tinv=np.linalg.inv(T)
Ab=T@Ar@Tinv; Bb=T@Br; cb=T@cr; Cb=C@Tinv
A14=Ab[:14,:14]; B14=Bb[:14]; c14=cb[:14]

s=1e-3
Hn=44
W_ih=np.zeros((3*Hn,8)); W_hh=np.zeros((3*Hn,Hn))
b_ih=np.zeros(3*Hn); b_hh=np.zeros(3*Hn)
Vm_=np.zeros((8,Hn)); cm=np.zeros(8)
Rg,Zg,Ng=0,Hn,2*Hn

def core_row(f):
    return (f@UA@Tinv)[:14]/s

for j in range(14):
    b_ih[Rg+j]=60.0; b_ih[Zg+j]=-60.0
    W_ih[Ng+j,:]=s*B14[j]; b_hh[Ng+j]=s*c14[j]
    W_hh[Ng+j,0:14]=A14[j,:]

actA=PA['act']; actB=PB['act']
for p_,u in enumerate(actA):
    j=14+p_
    W_ih[Rg+j,:]=PA['Wir'][u]; b_ih[Rg+j]=PA['bir'][u]
    W_hh[Rg+j,0:14]=core_row(PA['Whr'][u][PA['inact']])
    W_hh[Rg+j,14:30]=PA['Whr'][u][actA]
    b_hh[Rg+j]=PA['bhr'][u]+PA['Whr'][u][PA['inact']]@pA
    W_ih[Zg+j,:]=PA['Wiz'][u]; b_ih[Zg+j]=PA['biz'][u]
    W_hh[Zg+j,0:14]=core_row(PA['Whz'][u][PA['inact']])
    W_hh[Zg+j,14:30]=PA['Whz'][u][actA]
    b_hh[Zg+j]=PA['bhz'][u]+PA['Whz'][u][PA['inact']]@pA
    W_ih[Ng+j,:]=PA['Win_a'][u]; b_ih[Ng+j]=PA['bin_a'][u]
    W_hh[Ng+j,0:14]=core_row(PA['Whn'][u][PA['inact']])
    W_hh[Ng+j,14:30]=PA['Whn'][u][actA]
    b_hh[Ng+j]=PA['bhn_a'][u]+PA['Whn'][u][PA['inact']]@pA

for q,ub in enumerate(actB):
    j=30+q
    W_ih[Rg+j,:]=PB['Wir'][ub]; b_ih[Rg+j]=PB['bir'][ub]
    W_hh[Rg+j,0:14]=core_row(PB['Whr'][ub][PB['inact']]@M)
    W_hh[Rg+j,30:44]=PB['Whr'][ub][actB]
    b_hh[Rg+j]=PB['bhr'][ub]+PB['Whr'][ub][PB['inact']]@pB
    W_ih[Zg+j,:]=PB['Wiz'][ub]; b_ih[Zg+j]=PB['biz'][ub]
    W_hh[Zg+j,0:14]=core_row(PB['Whz'][ub][PB['inact']]@M)
    W_hh[Zg+j,30:44]=PB['Whz'][ub][actB]
    b_hh[Zg+j]=PB['bhz'][ub]+PB['Whz'][ub][PB['inact']]@pB
    W_ih[Ng+j,:]=PB['Win_a'][ub]; b_ih[Ng+j]=PB['bin_a'][ub]
    W_hh[Ng+j,0:14]=core_row(PB['Whn'][ub][PB['inact']]@M)
    W_hh[Ng+j,30:44]=PB['Whn'][ub][actB]
    b_hh[Ng+j]=PB['bhn_a'][ub]+PB['Whn'][ub][PB['inact']]@pB

for k in range(4):
    Vm_[k,0:14]=core_row(PA['V'][k][PA['inact']])
    Vm_[k,14:30]=PA['V'][k][actA]
    cm[k]=PA['cout'][k]+PA['V'][k][PA['inact']]@pA
for k in range(4):
    Vm_[4+k,0:14]=core_row(PB['V'][k][PB['inact']]@M)
    Vm_[4+k,30:44]=PB['V'][k][actB]
    cm[4+k]=PB['cout'][k]+PB['V'][k][PB['inact']]@pB

for nm,arr in [('W_ih',W_ih),('W_hh',W_hh),('b_ih',b_ih),('b_hh',b_hh),('V',Vm_),('c',cm)]:
    print(nm,arr.shape,'max abs %.4g'%np.abs(arr).max(),'finite',np.all(np.isfinite(arr)))
np.savez('/work/answer.npz',W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=Vm_,c=cm)
print('candidate rebuilt with constants')
print('constants V pA:',np.round(PA['V'][:,PA['inact']]@pA,5),' V pB:',np.round(PB['V'][:,PB['inact']]@pB,5))
