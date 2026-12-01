# WHY: compute measured E and F on validation sequences from pass 4
import numpy as np
Z=np.load('/work/pass_4.npz')
for lab,offs in [('A',0),('B',4)]:
    Ys=Z[lab+'__outputs']; YC=Z['answer__outputs'][:,:,offs:offs+4]
    y=Ys.reshape(-1,4); yh=YC.reshape(-1,4)
    E=np.sqrt(((yh-y)**2).sum()/((y-y.mean(0))**2).sum())
    YA=Ys[:,192:,:].reshape(-1,4); YAhat=YC[:,192:,:].reshape(-1,4)
    F=np.sqrt(((YAhat-YA)**2).sum()/((YA-YA.mean(0))**2).sum())
    print('%s: E=%.5f  F=%.5f'%(lab,E,F))
    print('   per-channel RMS err:',np.round(np.sqrt(((yh-y)**2).mean(0)),5),
          ' y std:',np.round(y.std(0),5))
