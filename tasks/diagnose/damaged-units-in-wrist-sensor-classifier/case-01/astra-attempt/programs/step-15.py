# WHY: Analyze cross-layer bias directions and pairwise Gram relationships as weight-only reconstruction constraints.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
B=z['W2'];B0=ini['W2'];D=B-B0
Y=np.c_[C[:,:,0],z['b1']]
dirs={}
for name,M,v in [('B',B,z['b2']),('dB',D,z['b2']-ini['b2']),
                 ('W3B',z['W3']@B,z['b3']),
                 ('W4W3B',z['W4']@z['W3']@B,z['b4'])]:
    for ridge in [0,.1,1,10]:
        dirs[name+str(ridge)]=-np.linalg.solve(M.T@M+ridge*np.eye(12),M.T@v)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print('DCs, bias, bias-balancing directions')
print(np.c_[np.arange(12),Y,dirs['B0'],dirs['dB0']])
print('Fit bias-balancing directions to incoming DC and bias weights')
for name,p in dirs.items():
    X=np.c_[np.ones(12),Y]
    coef=np.linalg.lstsq(X[good],p[good],rcond=None)[0]
    err=np.sqrt(np.mean((X[good]@coef-p[good])**2))
    print(name,'coef',coef,'relative error',err/np.std(p[good]))
# Offdiagonal Gram relationships between intact rows.
outs={'B':B,'dB':D,'B0':B0,'W3B':z['W3']@B,
      'T':(z['W4']-z['W4'].mean(axis=0))@z['W3']@B,
      'posT':(z['W4']-z['W4'].mean(axis=0))@np.maximum(z['W3'],0)@B}
pairs=np.array([(j,k) for j in good for k in good if j<k])
for dc in [0,1,4,16]:
    v=np.ones((2,48));v[:,0]=dc;v[:,1:4]=2;v[:,8:]=.2
    X=(C*np.sqrt(v)).reshape(12,-1)
    G=X@X.T
    g=G[pairs[:,0],pairs[:,1]]
    print('Gram DC weight',dc)
    for name,F in outs.items():
        K=F.T@F
        k=K[pairs[:,0],pairs[:,1]]
        print(name,round(np.corrcoef(g,k)[0,1],4),end='; ')
    print()
np.savez('/work/bias_directions.npz',**dirs)
