# WHY: Evaluate predicted signed fc1 update directions against fc1 row means, with weight-covariance whitening to reduce pre-existing class structure.
import numpy as np, itertools
z=np.load("/work/head.npz"); A,F=z["A"],z["F"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
cs=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
D=[]
for c in cs:
    q=np.zeros(12)
    for g,t in zip(groups,c):
        if t!=-1: q[g]=-1; q[t]=3
    D.append(q)
V=np.array(D)@A
y=F.mean(1)
Fc=F-y[:,None]
U,S,_=np.linalg.svd(Fc,full_matrices=False)
print("fc1 centered singular values",S[:20])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for transform in ["linear","tanh0.5","tanh1","tanh2","sign"]:
    T=V.copy()
    if transform.startswith("tanh"):
        T=np.tanh(float(transform[4:])*T/T.std(1,keepdims=True))
    if transform=="sign": T=np.sign(T)
    T-=T.mean(1,keepdims=True)
    print("\nTransform",transform)
    for strength in [0.,.5,1.,2.,4.,8.]:
        # Spectral covariance proxy for pre-existing structure; initialization-scale floor prevents singular amplification.
        eig=1/(1+strength*np.maximum(S*S-.35,0))
        K=(U*eig)@U.T
        scores=(T@K@y)/np.sqrt(np.einsum("ij,jk,ik->i",T,K,T))
        order=np.argsort(scores)[::-1]
        print("strength",strength,[(cs[i],round(float(scores[i]),5)) for i in order[:5]],
              "healthy/B2",round(float(scores[cs.index((1,-1,8))]),5),round(float(scores[cs.index((1,2,8))]),5))
    print("A1,C8 fixed; all B states at strength 2:")
    eig=1/(1+2*np.maximum(S*S-.35,0)); K=(U*eig)@U.T
    for t in [-1,2,4,7,9]:
        i=cs.index((1,t,8)); tv=T[i]
        print(t,"score",float(tv@K@y/np.sqrt(tv@K@tv)),"slope",float(tv@K@y/(tv@K@tv)))
