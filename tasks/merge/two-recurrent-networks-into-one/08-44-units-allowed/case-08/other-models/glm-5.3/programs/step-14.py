# WHY: find zero rows/columns, effective ranks, and subspace relations in each gate block of both sources
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)

def blocks(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    H=Wh.shape[1]
    return dict(Wir=Wi[:H],Wiz=Wi[H:2*H],Win=Wi[2*H:],
                Whr=Wh[:H],Whz=Wh[H:2*H],Whn=Wh[2*H:],
                bir=bi[:H],biz=bi[H:2*H],bin=bi[2*H:],
                bhr=bh[:H],bhz=bh[H:2*H],bhn=bh[2*H:],
                V=np.asarray(W[net+'_V']),c=np.asarray(W[net+'_c']))

for net in 'AB':
    P=blocks(net); print('=====',net)
    for k in ['Whr','Whz','Whn','Wir','Wiz','Win','V']:
        M=P[k]
        zr=np.where(np.linalg.norm(M,axis=1)==0)[0]
        zc=np.where(np.linalg.norm(M,axis=0)==0)[0]
        s=np.linalg.svd(M,compute_uv=False)
        print(k,'shape',M.shape,'zero rows',zr,'zero cols',zc)
        print('   sv[:6]',np.round(s[:6],3),' #sv>1e-6*max:',int(np.sum(s>1e-6*s[0])),
              ' #sv>1e-3*max:',int(np.sum(s>1e-3*s[0])),
              ' #sv>1e-2*max:',int(np.sum(s>1e-2*s[0])))
    # row space relation between Whr and Whz
    def rowbasis(M):
        U,S,Vt=np.linalg.svd(M)
        r=int(np.sum(S>1e-10*S[0]))
        return Vt[:r]
    Br=rowbasis(P['Whr']); Bz=rowbasis(P['Whz'])
    # principal angles
    qa=np.linalg.svd(Br@Bz.T,compute_uv=False)
    print('principal cosines row(Whr) vs row(Whz):',np.round(qa,4))
    # column norm distributions
    for k in ['Whr','Whz','Whn','V']:
        cn=np.linalg.norm(P[k],axis=0)
        print(k,'col norms sorted desc[:20]',np.round(np.sort(cn)[::-1][:20],2))
        print(k,'col norms asc[:20]',np.round(np.sort(cn)[:20],4))
