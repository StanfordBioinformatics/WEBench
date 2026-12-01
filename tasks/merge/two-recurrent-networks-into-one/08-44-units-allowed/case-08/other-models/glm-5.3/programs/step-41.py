# WHY: compute measured E_A and E_B on validation sequences and compare with analytic estimates
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
Z=np.load('/work/pass_3.npz')
yA=Z['A__outputs'].reshape(-1,4); yB=Z['B__outputs'].reshape(-1,4)
yC=Z['answer__outputs'].reshape(-1,8)
for lab,y,offs in [('A',yA,0),('B',yB,4)]:
    yhat=yC[:,offs:offs+4]
    ybar=y.mean(0)
    num=((yhat-y)**2).sum()
    den=((y-ybar)**2).sum()
    E=np.sqrt(num/den)
    print('E_%s (measured, 4 seqs) = %.5f'%(lab,E))
    # final-quarter F (steps 193..256)
    YA=Z[lab+'__outputs'][:,192:,:].reshape(-1,4)
    YC=Z['answer__outputs'][:,192:,offs:offs+4]
    ybar2=YA.mean(axis=(0,1)) if False else YA.reshape(-1,4).mean(0)
    num2=((YC-YA)**2).sum(); den2=((YA-YA.reshape(-1,4).mean(0))**2).sum()
    print('F_%s (measured) = %.5f'%(lab,np.sqrt(num2/den2)))
    print('  per-channel RMS err:',np.sqrt(((yhat-y)**2).mean(0)),
          ' per-channel std of y:',y.std(0))
