# WHY: dissect the 48-unit closed core vs 16 gate units: exact zero patterns, ranks, and possible planted low-rank structure
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=250)

for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V'])
    H=64
    Whr=Wh[:H];Whz=Wh[H:2*H];Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    na=len(act)
    print('=====',net,'|act|',len(act),'|inact|',len(inact))
    # exact zeros?
    print('Whn[inact][:,act] max abs:',np.abs(Whn[inact][:,act]).max())
    print('Whr[act][:,act] max abs:',np.abs(Whr[act][:,act]).max(),
          ' Whn[act][:,act] max abs:',np.abs(Whn[act][:,act]).max())
    print('Whz[act][:,act] max abs:',np.abs(Whz[act][:,act]).max())
    # core matrix: inactive units' n-gate reads of inactive states
    C=Whn[np.ix_(inact,inact)]
    s=np.linalg.svd(C,compute_uv=False)
    print('core Whn[inact,inact]: shape',C.shape,'rank',np.sum(s>1e-10*s[0]),
          'sv[:15]',np.round(s[:15],3),'#sv>1e-2max',int(np.sum(s>1e-2*s[0])))
    # row/col norm stats of core
    rn=np.linalg.norm(C,axis=1); cn=np.linalg.norm(C,axis=0)
    print('core row norms min/max',rn.min(),rn.max(),'col norms min/max',cn.min(),cn.max())
    # gate units read of core
    G=Whn[np.ix_(act,inact)]
    sg=np.linalg.svd(G,compute_uv=False)
    print('Whn[act,inact] rank',np.sum(sg>1e-10*sg[0]),'sv[:10]',np.round(sg[:10],3))
    # input weights row norms by group (n gate)
    Win=Wi[2*H:]
    print('Win row norms act:',np.round(np.linalg.norm(Win[act],axis=1),3))
    print('Win row norms inact min/max',np.linalg.norm(Win[inact],axis=1).min(),np.linalg.norm(Win[inact],axis=1).max())
    Wir=Wi[:H];Wiz=Wi[H:2*H]
    print('Wir row norms act:',np.round(np.linalg.norm(Wir[act],axis=1),3))
    print('Wiz row norms act:',np.round(np.linalg.norm(Wiz[act],axis=1),3))
    print('Whr[act] row norms:',np.round(np.linalg.norm(Whr[act],axis=1),3))
    print('Whz[act] row norms:',np.round(np.linalg.norm(Whz[act],axis=1),3))
    print('V[:,act]:',np.round(V[:,act],3))
    # constant gates for core units
    rr=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zz=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    print('core r const: mean %.3f range [%.3f,%.3f]'%(rr.mean(),rr.min(),rr.max()))
    print('core z const: mean %.3f range [%.3f,%.3f]'%(zz.mean(),zz.min(),zz.max()))
    print('core bhn absmax',np.abs(bh[2*H:][inact]).max(),'core bin absmax',np.abs(bi[2*H:][inact]).max())
    print('core Win absmax',np.abs(Win[inact]).max())
