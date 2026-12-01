# WHY: Compare incoming and outgoing weight-update Gram matrices and their approximate conservation relations.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); q=np.load('/work/initial.npz')
good=np.array([0,1,2,3,5,8,9,10,11]); bad=np.array([4,6,7])
A=np.column_stack([z['W1'],z['b1']]); A0=np.column_stack([q['W1'],q['b1']])
B=z['W2']; B0=q['W2']; dA=A-A0; dB=B-B0
pairs=np.array([(i,j) for i in good for j in good if i>j])
GG={'A':A@A.T,'dA':dA@dA.T,'A_gain':A@A.T-A0@A0.T,
    'B':B.T@B,'dB':dB.T@dB,'B_gain':B.T@B-B0.T@B0,
    'B_cross':B0.T@dB+dB.T@B0}
for n in ['A','dA','A_gain']:
    y=GG[n][pairs[:,0],pairs[:,1]]
    print(n)
    for m in ['B','dB','B_gain','B_cross']:
        x=GG[m][pairs[:,0],pairs[:,1]]
        print(m,'corr',np.corrcoef(x,y)[0,1],'slope',np.cov(x,y)[0,1]/np.var(x))
print('dB gram')
print(np.round(GG['dB'],3))
print('A gain diagonals',np.round(np.diag(GG['A_gain']),3))
print('B gain diagonals',np.round(np.diag(GG['B_gain']),3))
# Contrast low-frequency weight metrics.
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
for nf in [1,2,3,5,10]:
    F=Y[:,:,:nf].reshape(12,-1); G=F@F.T
    print('DCT',nf,[(k,round(np.corrcoef(G[pairs[:,0],pairs[:,1]],GG[k][pairs[:,0],pairs[:,1]])[0,1],3)) for k in ['B','dB','B_gain']])
np.savez('/work/balance_grams.npz',**GG)
