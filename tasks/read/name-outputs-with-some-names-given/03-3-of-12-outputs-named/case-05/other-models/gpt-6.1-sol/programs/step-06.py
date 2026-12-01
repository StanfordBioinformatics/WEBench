# WHY: Compare output-weight geometry with stated breed descriptors; this uses no network behavior.
import numpy as np,itertools
w=np.load('/work/weights.npz')
c=np.load('/work/contractions.npz')
names=['Abyssinian','Bengal','Great Pyrenees','Maine Coon','Miniature Pinscher','Newfoundland','Pomeranian','Pug','Samoyed','Scottish Terrier','Shiba Inu','Wheaten Terrier']
# Columns: cat, white, warm coat, dark coat, patterned, long/fluffy,
# erect ears, short face, body size, curly/wiry coat.
F=np.array([
[1,.05,.90,.15,.15,.05,1,.20,.20,0],
[1,.05,.60,.40,1,.05,1,.10,.30,0],
[0,1,.10,0,.05,.65,0,.10,1,.10],
[1,.20,.30,.35,.70,1,1,0,.50,.20],
[0,.02,.35,.85,.20,0,.90,.10,0,0],
[0,.05,.05,.95,.05,.80,0,.20,1,.30],
[0,.15,.85,.10,.05,1,1,.10,0,.10],
[0,.40,.50,.35,.15,0,0,1,.10,0],
[0,1,0,0,0,1,1,.05,.70,.10],
[0,.05,.05,.95,.05,.80,1,.10,.15,.70],
[0,.25,.85,.15,.10,.30,1,.05,.35,0],
[0,.35,.75,.05,.05,.80,0,.10,.40,1],
],float)
F=(F-F.mean(0))/(F.std(0)+1e-12)
graphs=[]
for key in ['fc2','fc1','conv5','conv3']:
    a=c[key]
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    g=a@a.T
    g=g-g.mean(0)-g.mean(1)[:,None]+g.mean()
    graphs.append(g)
G=sum(graphs[:3])/3
unknown=[0,1,2,3,4,5,6,9,10]
remaining=[0,1,2,3,4,5,7,8,10]
P=np.zeros((362880,12),np.int8)
P[:,7]=6;P[:,8]=11;P[:,11]=9
P[:,unknown]=np.array(list(itertools.permutations(remaining)),np.int8)
parts=np.zeros((len(P),10))
for u in range(12):
    for v in range(u+1,12):
        parts+=2*G[u,v]*(F[P[:,u]]*F[P[:,v]])
# Fixed descriptor weighting variants, with species/color emphasized.
weights=np.array([
[4,2,1,2,1,1,.5,1,.2,.2],
[4,2,1,2,.5,2,1,1,.2,.5],
[4,1,1,1,1,2,1,1,.5,.5],
[4,1,1,1,2,1,1,1,.2,.2],
[8,2,1,2,1,1,.5,1,.2,.2],
[4,2,2,2,.5,.5,.5,1,.2,.2],
[4,2,1,2,.5,1,2,1,.2,.2],
])
for q in weights:
    score=parts@q
    ix=np.argsort(score)[-5:][::-1]
    print('WEIGHTS',q)
    for k in ix:
        print(round(score[k],3),P[k].tolist())
rng=np.random.default_rng(133)
base=np.array([4,2,1,2,1,1,.5,1,.2,.2])
counts=np.zeros((12,12),int)
wins={}
for t in range(300):
    q=base*np.exp(rng.normal(0,.6,10))
    ix=np.argmax(parts@q)
    key=tuple(P[ix])
    wins[key]=wins.get(key,0)+1
    counts[np.arange(12),P[ix]]+=1
print('PERTURBED-DESCRIPTOR COUNTS\n',counts)
print('MOST FREQUENT')
for p,n in sorted(wins.items(),key=lambda z:-z[1])[:12]:
    print(n,p)
np.savez('/work/semantic_graph.npz',F=F,P=P,G=G,parts=parts,counts=counts)
