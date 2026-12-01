# WHY: compute per-gate block ranks, singular values, bias ranges, and A-vs-B differences from the read-only weights
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)

def blocks(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    H=Wh.shape[1]
    return dict(
        Wir=Wi[:H],Wiz=Wi[H:2*H],Win=Wi[2*H:],
        Whr=Wh[:H],Whz=Wh[H:2*H],Whn=Wh[2*H:],
        bir=bi[:H],biz=bi[H:2*H],bin=bi[2*H:],
        bhr=bh[:H],bhz=bh[H:2*H],bhn=bh[2*H:],
        V=np.asarray(W[net+'_V']),c=np.asarray(W[net+'_c']))

for net in 'AB':
    P=blocks(net)
    print('=====',net)
    for k in ['Whr','Whz','Whn']:
        M=P[k]; s=np.linalg.svd(M,compute_uv=False)
        print(k,'rank',np.sum(s>1e-10*s[0]),'sv[:10]',np.round(s[:10],4),'sv[-3:]',s[-3:])
    for k in ['Wir','Wiz','Win']:
        M=P[k]; s=np.linalg.svd(M,compute_uv=False)
        print(k,'rank',np.sum(s>1e-10*s[0]),'sv[:10]',np.round(s[:10],4))
    print('bias ranges: bhr[%.3f,%.3f] bhz[%.3f,%.3f] bhn[%.3f,%.3f]'%(
        P['bhr'].min(),P['bhr'].max(),P['bhz'].min(),P['bhz'].max(),P['bhn'].min(),P['bhn'].max()))
    print('bir[%.3f,%.3f] biz[%.3f,%.3f] bin[%.3f,%.3f]'%(
        P['bir'].min(),P['bir'].max(),P['biz'].min(),P['biz'].max(),P['bin'].min(),P['bin'].max()))
    print('V row norms',np.linalg.norm(P['V'],axis=1),'c',P['c'])
    print('Whn col norms range',np.linalg.norm(P['Whn'],axis=0).min(),np.linalg.norm(P['Whn'],axis=0).max())
    print('Whz col norms range',np.linalg.norm(P['Whz'],axis=0).min(),np.linalg.norm(P['Whz'],axis=0).max())

A=blocks('A'); B=blocks('B')
for k in ['Whr','Whz','Whn','Wir','Wiz','Win']:
    d=np.linalg.norm(A[k]-B[k])/np.linalg.norm(A[k])
    print('rel diff A vs B',k,'%.4f'%d)
