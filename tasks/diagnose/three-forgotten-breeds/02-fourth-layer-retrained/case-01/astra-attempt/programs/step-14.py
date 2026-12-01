# WHY: Check robustness of the weight-only three-class bias alignment under scale changes and grouped-layer exclusions.
import numpy as np, itertools
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=dd['K']; b=z['conv4_b']; U=z['conv3_w'].reshape(96,-1)
X=np.column_stack([np.ones(96),K.sum(1),K@z['conv3_b'],K@U.sum(1),K@np.linalg.norm(U,axis=1)])
C=z['fc2_w']-z['fc2_w'].mean(0)
D0=C@z['fc1_w']@z['conv6_w'].sum((2,3))@z['conv5_w'].sum((2,3))
triples=np.array(list(itertools.combinations(range(16),3)))
summary=[]
for mode in ['raw','unit','column_rms','column_rms_unit','column_sqrt_rms_unit']:
    D=D0.copy()
    if 'column' in mode:
        den=np.sqrt(np.mean(D*D,axis=0))
        if 'sqrt_rms' in mode: den=np.sqrt(den)
        D/=np.maximum(den,1e-8)
    if 'unit' in mode:
        D/=np.linalg.norm(D,axis=1,keepdims=True)
    for exclude in [-1,0,1,2,3]:
        ix=np.ones(96,dtype=bool)
        if exclude>=0: ix[24*exclude:24*(exclude+1)]=False
        xx=X[ix]; P=np.eye(ix.sum())-xx@np.linalg.pinv(xx)
        r=P@b[ix]; E=D[:,ix]@P
        V=-E[triples].sum(1)
        scores=(V@r)/np.maximum(np.linalg.norm(V,axis=1),1e-10)
        order=np.argsort(scores)[::-1]
        target=np.where(np.all(triples==[5,6,15],1))[0][0]
        print(mode,'excluded',exclude,'top',[(triples[t].tolist(),round(float(scores[t]),3)) for t in order[:4]],
              'rank_5_6_15',int(np.where(order==target)[0][0])+1)
        summary.append(scores)
np.savez('/work/triple_bias_robustness.npz',triples=triples,scores=np.array(summary))
