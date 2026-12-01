# WHY: Compare conv4 with class-specific weight subspaces, including correlated and whitened directions.
import numpy as np
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=d['K4']
D0=w['fc2_w']-w['fc2_w'].mean(0)
print("Spatial weight RMS:")
for l in range(1,7):
    x=w[f'conv{l}_w']
    print(l, "dc frac",np.linalg.norm(x.mean((2,3)))*np.sqrt(x.shape[2]*x.shape[3])/np.linalg.norm(x),
          "bias-sum corr",np.corrcoef(x.sum((1,2,3)),w[f'conv{l}_b'])[0,1])
print("conv4 group row-sum/bias correlations",
      [np.corrcoef(K[g*24:g*24+24].sum(1),w['conv4_b'][g*24:g*24+24])[0,1] for g in range(4)])
for nm in ['signed','positivehead','pos2layers','pos3layers','allpos']:
    A=d[nm].copy()
    A-=A.mean(0)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    print('\n',nm, 'singular',s)
    for exponent in [0,0.5,1]:
        B=(U[:,s>1e-8]*s[s>1e-8]**(1-exponent))@V[s>1e-8]
        energy=(B*B).sum(1)
        print('whiten',exponent,':',np.sum((B@K)*B,axis=1)/energy)
    # dual directions isolate one class against the remaining directions
    dual=np.linalg.pinv(A).T
    print('dual-rayleigh', np.sum((dual@K)*dual,axis=1)/np.sum(dual*dual,axis=1))
    print('class-coordinate-diagonal', np.diag(A@K@np.linalg.pinv(A)))
    print('class-coordinate-bias',dual@w['conv4_b'])
    print('row-normalized-conv4',np.sum((A@(K/np.linalg.norm(K,axis=1)[:,None]))*A,1)/np.sum(A*A,1))
    print('column-normalized-conv4',np.sum((A@(K/np.linalg.norm(K,axis=0)[None,:]))*A,1)/np.sum(A*A,1))
