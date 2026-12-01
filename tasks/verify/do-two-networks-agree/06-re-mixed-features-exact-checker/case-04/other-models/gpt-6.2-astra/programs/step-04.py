# WHY: Inspect cross-network matches of symbolic groups and the geometry of unshared first-layer affine forms.
import pickle,numpy as np
reps,intervals,diff=pickle.load(open('/work/analysis.pkl','rb'))
cert=np.load('/work/cert.npz')
def groups(n,l):
    return set(cert[f"{n}_group"][l-1,cert[f"{n}_kind"][l-1]==2].astype(int))
for l in range(1,4):
    a,b=groups('a',l),groups('b',l)
    print(l,'common',len(a&b),'A only',len(a-b),'B only',len(b-a))
    if l!=1: continue
    for n,gs in [('a',a-b),('b',b-a)]:
        rows=[]
        for g in sorted(gs):
            v=reps[(l,g)]
            c=v.get((-1,0),0)
            v16=np.array([v.get((0,i),0) for i in range(16)])
            r=sum(abs(v16))
            rows.append(((c+r)/r,g,c,r,v16))
        print(n,'most narrowly positive rows of unmatched groups')
        for f,g,c,r,v16 in sorted(rows,key=lambda z:z[0])[:25]:
            print('g,c,r,u/r',g,c,r,round(f,4),'dir',v16)
