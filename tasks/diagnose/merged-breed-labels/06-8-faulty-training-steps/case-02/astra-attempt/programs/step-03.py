# WHY: Compute head weight correlations, column summaries, and algebraic alignments only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load('/work/weights.npz')
F=z['fc1_w']; b=z['fc1_b']; V=z['fc2_w']; c=z['fc2_b']
print('fc2 row correlations\n',np.corrcoef(V))
print('fc2 row cosine\n',V@V.T/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
s=F.sum(1)
print('fc1 row sums quantiles',np.quantile(s,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('fc1 column means quantiles',np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 column sums quantiles',np.quantile(V.sum(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 row means, restricted by fc1 row-sum quartile')
for mask in [(s<-.5),(s>=-.5)&(s<0),(s>=0)&(s<.5),(s>=.5),s>1]:
    print('n=',mask.sum(),'rowmeans',V[:,mask].mean(1))
print('head parameter products, not activations:')
print('V times fc1 row sums:',V@s)
print('V times fc1 biases:',V@b)
print('fc1 row and fc2 column stats, by descending fc1 row sum:')
for k in np.argsort(s)[::-1]:
    print(k,'Fsum/b',round(s[k],3),round(b[k],3),'Vmean/sd',round(V[:,k].mean(),3),round(V[:,k].std(),3),'V',V[:,k])
