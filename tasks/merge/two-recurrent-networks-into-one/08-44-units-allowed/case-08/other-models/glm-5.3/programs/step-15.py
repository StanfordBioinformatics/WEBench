# WHY: identify gate-active units, their constant-gate counterparts, and the read/write block structure of both sources
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=250)

for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']); c=np.asarray(W[net+'_c'])
    H=64
    Whr=Wh[:H];Whz=Wh[H:2*H];Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    print('=====',net,'active (nonzero r/z rows):',act)
    print('  n active:',len(act),'n inactive:',len(inact))
    # constant gate values for inactive units
    r_const=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    z_const=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    print('  inactive r consts:',np.round(r_const,4))
    print('  inactive z consts:',np.round(z_const,4))
    # are they exactly 0 or 1?
    print('  r const unique rounded:',np.unique(np.round(r_const,6)),'z const:',np.unique(np.round(z_const,6)))
    # column norms split by active set
    for k,M in [('Whr',Whr),('Whz',Whz),('Whn',Whn),('V',V)]:
        cn=np.linalg.norm(M,axis=0)
        print(' ',k,'col norms on active:',np.round(cn[act],2))
        print(' ',k,'col norms on inactive: min %.2f max %.2f mean %.2f'%(cn[inact].min(),cn[inact].max(),cn[inact].mean()))
    # do inactive units read active units? Whn rows of inactive units, columns on active
    print('  Whn[inact][:,act] norm frac: %.4f'%(np.linalg.norm(Whn[inact][:,act])/np.linalg.norm(Whn[inact])))
    print('  Whn[act][:,inact] norm frac: %.4f'%(np.linalg.norm(Whn[act][:,inact])/np.linalg.norm(Whn[act])))
    print('  Whn[act][:,act] norm frac: %.4f'%(np.linalg.norm(Whn[act][:,act])/np.linalg.norm(Whn[act])))
    print('  Whr[act][:,act] frac %.4f, Whr[act][:,inact] frac %.4f'%(
        np.linalg.norm(Whr[act][:,act])/np.linalg.norm(Whr[act]),np.linalg.norm(Whr[act][:,inact])/np.linalg.norm(Whr[act])))
    print('  V[:,act] norm frac: %.4f'%(np.linalg.norm(V[:,act])/np.linalg.norm(V)))
    # biases of active vs inactive in n gate
    print('  bhn[act]:',np.round(bh[2*H:][act],3))
    print('  bin[act]:',np.round(bi[2*H:][act],3))
    print('  bhn[inact] range:',bh[2*H:][inact].min(),bh[2*H:][inact].max())
    print('  bin[inact] range:',bi[2*H:][inact].min(),bi[2*H:][inact].max())
