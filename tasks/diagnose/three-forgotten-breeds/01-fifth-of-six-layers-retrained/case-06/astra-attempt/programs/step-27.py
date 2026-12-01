# WHY: Measure negative conv5 weight/bias discrepancies on class-selective channels using only weight-derived associations.
import numpy as np
from scipy.special import softmax
z=np.load('/work/weights.npz'); p=np.load('/work/signpaths.npz')
B=z['conv5_w'][:,:,0,:]; occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
for key in ['all_all_all','positive_all_all','positive_positive_all','gate_soft_all','top_positive_all']:
    G=p[key].copy()
    G=G/np.linalg.norm(G,axis=1,keepdims=True)
    # Center and scale associations channelwise to compare competing classes.
    V=(G-G.mean(0))/(G.std(0)+1e-8)
    print('\n',key)
    for t in [0.5,1,2,4,8,100]:
        Q=softmax(t*V,axis=0)
        scores=[]
        for m in [.6,.7,.8,.9]:
            r=z['conv5_b']+m*A.sum(1)+.1
            s=Q@r/Q.sum(1)
            scores.append(s)
        print('temperature',t,'at .7',np.round(scores[1],3),
              'ranks',[np.argsort(s)[:5].tolist() for s in scores])
    # Highest-association channels for each class, with their bias discrepancies.
    if key=='positive_positive_all':
        for j in range(16):
            ii=np.argsort(-V[j])[:8]
            r=z['conv5_b']+.75*A.sum(1)+.1
            print('class',j,'channels',ii.tolist(),'r',np.round(r[ii],3))
