# WHY: Compare class-triplet templates to weight-only affine residuals; no behavioral data are loaded or fitted.
import numpy as np, itertools
z=np.load('/work/weights.npz'); paths=np.load('/work/signpaths.npz')
B=z['conv5_w'][:,:,0,:]; occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
trip=np.array(list(itertools.combinations(range(16),3)))
allr=[]
for m in [.65,.75,.85]:
    r=z['conv5_b']+m*A.sum(1)+.1
    for centered in [False,True]:
        r0=r-r.mean() if centered else r
        for key in ['all_all_all','all_positive_all','all_all_positive',
                    'positive_all_all','positive_positive_all','positive_positive_positive',
                    'gate_soft_all','gate_soft_positive','top_positive_all','top_positive_positive']:
            G=paths[key].copy()
            G-=G.mean(0)
            for norm in ['raw','channel','sign']:
                if norm=='channel':
                    G=G/(np.sqrt((G*G).mean(0))+1e-4)
                # A triplet's expected direction is the negative sum of its class covectors.
                T=-G[trip].sum(1)
                if norm=='sign': T=np.tanh(T/(np.sqrt((G*G).mean(0))+1e-4))
                if centered: T-=T.mean(1,keepdims=True)
                cosine=T@r0/(np.linalg.norm(T,axis=1)*np.linalg.norm(r0)+1e-12)
                order=np.argsort(-cosine)
                allr.append((m,centered,key,norm,trip[order[0]].tolist(),float(cosine[order[0]])))
                if m==.75 and norm in ['raw','channel']:
                    print(key,'center',centered,norm,'top',
                          [(trip[t].tolist(),round(float(cosine[t]),3)) for t in order[:5]])
print('\nBest-triplet inclusion counts across fixed weight-only variants:')
counts=np.zeros(16,int)
for row in allr:
    counts[row[4]]+=1
print(counts)
print('most frequent triplets')
from collections import Counter
print(Counter(tuple(row[4]) for row in allr).most_common(20))
