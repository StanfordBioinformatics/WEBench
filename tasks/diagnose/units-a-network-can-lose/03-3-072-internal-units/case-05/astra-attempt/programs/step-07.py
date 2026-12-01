# WHY: Inspect the unresolved pair and locate near-proportional symbolic rows using weight-only comparisons.
import numpy as np
D=np.load('/work/weights.npz'); S=np.load('/work/symbolic.npz')
C,T=S['C'],S['T']; V=np.load('/work/V.npy')
for j in [145,364,295,1431]:
    print('row',j,'w3',D['W3'][0,j],'bias',D['b2'][j],
          'raw signs',np.count_nonzero(D['W2'][j]>0),np.count_nonzero(D['W2'][j]<0),
          'hinge signs',np.count_nonzero(C[j]>0),np.count_nonzero(C[j]<0))
    print('affine',T[j])
print('pair residual weighted sum',
      D['W3'][0,295]*.09375-D['W3'][0,1431]*.25)
print('pair input affine',np.r_[D['W1'][347],D['b1'][347]])
for name,M in [('raw',np.column_stack((D['W2'],D['b2']))),('hinges',C),('semantic',V)]:
    norms=np.linalg.norm(M,axis=1)
    Q=M/norms[:,None]
    corr=Q@Q.T
    np.fill_diagonal(corr,0)
    order=np.argsort(np.max(abs(corr),axis=1))[::-1][:25]
    print(name,'nearest row similarities')
    for j in order:
        k=np.argmax(abs(corr[j]))
        if j<k:
            rat=(M[j]@M[k])/(M[k]@M[k])
            diff=M[j]-rat*M[k]
            print(int(j),int(k),'corr',corr[j,k],'ratio',rat,'resid_norm',np.linalg.norm(diff))
print('b2 extremes',list(zip(np.argsort(D['b2'])[-25:],np.sort(D['b2'])[-25:])))
print('first pair row295 entries',D['W2'][295,[347,890]],
      'row1431 entries',D['W2'][1431,[347,890]])
