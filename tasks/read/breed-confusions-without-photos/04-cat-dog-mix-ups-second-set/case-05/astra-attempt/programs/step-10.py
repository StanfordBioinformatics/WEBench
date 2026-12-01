# WHY: Enumerate the public label-cycle structures and compare their analytic Gram matrices with weight Gram matrices, using fixed world-knowledge trait priors only.
import numpy as np, itertools
from collections import defaultdict
np.set_printoptions(precision=3,suppress=True,linewidth=180)
cats=[0,3,4,7]; dogs=[1,2,5,6]
records=[]
for cd in itertools.permutations(dogs):
 for dc in itertools.permutations(cats):
    sig=np.zeros(8,dtype=int); sig[cats]=cd; sig[dogs]=dc
    seen=set(); cycles=[]
    for i in range(8):
        if i not in seen:
            cyc=[]; k=i
            while k not in seen:seen.add(k);cyc.append(k);k=int(sig[k])
            cycles.append(cyc)
    if max(map(len,cycles))>4:continue
    for bits in itertools.product([False,True],repeat=len(cycles)):
        major=np.arange(8); minor=sig.copy()
        for cyc,high in zip(cycles,bits):
            if high:major[cyc]=sig[cyc];minor[cyc]=cyc
        records.append((sig.copy(),cycles,bits,major,minor))
print("records",len(records),"unique majority maps",len({tuple(x[3]) for x in records}))
np.savez('/work/cycle_hypotheses.npz',sigma=np.array([r[0] for r in records]),major=np.array([r[3] for r in records]),minor=np.array([r[4] for r in records]))
# Traits: cat, warm coat, white coat, markings, long fur, long drooping ears, hound type.
traits=np.array([
 [1,.95,.05,.05,0,0,0],
 [0,.65,.60,.65,.05,1,1],
 [0,.50,.65,.65,.05,.65,1],
 [1,.70,.10,1,.10,0,0],
 [1,.10,.35,1,.10,0,0],
 [0,.45,.20,.25,1,1,.1],
 [0,.25,.80,.95,.65,.70,.3],
 [1,.35,.30,.70,1,0,0]
],float)
P=np.eye(8)-np.ones((8,8))/8
tc=traits-traits.mean(0);tc=tc/np.maximum(np.linalg.norm(tc,axis=0),1e-9)
species=np.array([1,-1,-1,1,1,-1,-1,1],float)
Ks={
 'species':np.outer(species,species)/8,
 'traits':tc@np.diag([1,1,.5,1,.5,.3,.5])@tc.T,
 'family':tc@np.diag([.6,.3,.2,.6,.2,.2,2])@tc.T,
}
A=W['fc2_w']-W['fc2_w'].mean(0)
Gs={'fc2':A@A.T,'head':(A@W['fc1_w'])@(A@W['fc1_w']).T}
for key,K in Ks.items():
    K=P@K@P;K=K/np.trace(K)*7
    for gname,G in Gs.items():
        vg=G.reshape(-1);vg=vg/np.linalg.norm(vg)
        best={}
        for rho in [.2,.5,.8]:
          R=(1-rho)*P+rho*K
          for alpha in [.15,.35,.6,.85]:
            for rec in records:
                sig,cycs,bits,major,minor=rec
                T=np.zeros((8,8));T[np.arange(8),major]=1;T[np.arange(8),minor]+=alpha
                H=P@T.T@R@T@P
                # A fixed comparison of weight geometry, not behavior fitting.
                score=float(H.reshape(-1)@vg/np.linalg.norm(H))
                keymap=tuple(major)
                if keymap not in best or score>best[keymap][0]:
                    best[keymap]=(score,tuple(sig),rho,alpha)
        ranked=sorted(best.items(),key=lambda x:x[1][0],reverse=True)
        print("\nPRIOR",key,"GRAM",gname)
        for f,z in ranked[:10]:print("major",f,"score,sigma,rho,alpha",z)
