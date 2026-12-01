# WHY: Rank three-class weight-space explanations using nonnegative least squares between weight-derived tensors only.
import numpy as np, itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz')
m=np.load('/work/weight_maps.npz')
S3=z['conv3_w'].sum((2,3))
V=z['conv3_w'].reshape(96,-1)
b=z['conv3_b']
triples=np.array(list(itertools.combinations(range(16),3)))
all_scores=[]; configs=[]
for mapname in ['linear','positive','soft']:
 for nuisance in ['constant','constant_norm']:
    B=m[mapname].T.copy()
    N=np.ones((96,1))
    if nuisance=='constant_norm':
        N=np.column_stack([N,np.linalg.norm(V,axis=1)])
    Q=np.linalg.qr(N)[0]
    D=-(B-Q@(Q.T@B))
    D/=np.linalg.norm(D,axis=0,keepdims=True)
    for direction in ['uniform','conv2_norm','conv2_absbias','conv2_posbias']:
     for mu in [.1,.2,.3,.4,.6]:
        r=b+mu*(S3@m[direction])
        r-=Q@(Q.T@r)
        scores=[]
        for tri in triples:
            coef,err=nnls(D[:,tri],r)
            scores.append(1-err**2/(r@r))
        scores=np.array(scores)
        all_scores.append(scores)
        configs.append((mapname,nuisance,direction,mu))
all_scores=np.array(all_scores)
# Equal-weight ranks avoid comparing arbitrary scales among weight contractions.
ranks=np.argsort(np.argsort(-all_scores,axis=1),axis=1)
for mapname in ['linear','positive','soft']:
    ix=np.array([c[0]==mapname for c in configs])
    av=ranks[ix].mean(0)
    print("\nMAP",mapname,"best triples by average rank")
    for k in np.argsort(av)[:12]: print(triples[k],round(av[k],2),round(all_scores[ix,k].mean(),3))
print("\nEach direction, positive/soft maps, mu>=.2")
for direction in ['uniform','conv2_norm','conv2_absbias','conv2_posbias']:
    ix=np.array([c[0]!='linear' and c[2]==direction and c[3]>=.2 for c in configs])
    av=ranks[ix].mean(0)
    print(direction,[(triples[k].tolist(),round(av[k],1)) for k in np.argsort(av)[:6]])
np.savez('/work/triple_weights.npz',triples=triples,scores=all_scores,ranks=ranks,configs=np.array(configs,dtype=str))
# Independent descriptive summary of the already-completed second suite.
from scipy.special import softmax
P=np.stack([np.load(f'/work/pass_{25+j}.npz')['source__outputs'] for j in range(16)])
print("\nSecond suite: class, own wins, own mean/max, own mean probability")
for j in range(16):
    print(j,int((P[j].argmax(1)==j).sum()),np.round([P[j,:,j].mean(),P[j,:,j].max(),
        softmax(P[j],axis=1)[:,j].mean()],3))
np.save('/work/fur_results.npy',P)
