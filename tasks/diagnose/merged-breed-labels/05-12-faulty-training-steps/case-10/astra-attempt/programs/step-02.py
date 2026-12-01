# WHY: Compare classifier rows on weight-defined hidden-unit subsets, without evaluating network activations.
import numpy as np
z=np.load('/work/head.npz')
A,b,F,d=[z[k] for k in ['A','b','F','d']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
metrics={
 'fc1_row_mean':F.mean(1),
 'fc1_row_norm':np.linalg.norm(F,axis=1),
 'fc1_bias':d,
 'fc2_col_std':A.std(0),
 'fc2_col_max':A.max(0),
 'fc2_col_mean':A.mean(0),
}
print('Row norm',np.linalg.norm(A,axis=1))
print('Row max/min',np.stack([A.max(1),A.min(1)],axis=1))
for name,v in metrics.items():
    order=np.argsort(v)
    print(name, 'correlation with fc2 rows')
    print([round(np.corrcoef(v,row)[0,1],3) for row in A])
    print('fc2 row means by quartile of',name)
    print(np.array([A[:,q].mean(1) for q in np.array_split(order,4)]).T)
print("fc2 row sums sorted columns by fc1 mean")
order=np.argsort(F.mean(1))
print(order)
print("Class-column winners",np.bincount(A.argmax(0),minlength=12))
print("Class-column losers",np.bincount(A.argmin(0),minlength=12))
print("fc2 row inner products")
print(A@A.T)
print('fc1 column means',F.mean(0))
print('attention norm and extrema',np.linalg.norm(W['attn_q']),W['attn_q'].min(),W['attn_q'].max())
