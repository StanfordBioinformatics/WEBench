# WHY: Characterize the unmatched symbolic preactivations and their roles in later layers from coefficients and box bounds.
import pickle, numpy as np
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
for l in [2,3]:
    shared=set(G['A'][l-1,K['A'][l-1]==2])&set(G['B'][l-1,K['B'][l-1]==2])
    for N in ['A']:
        z=np.array(log[l]['Z'][N],float)/log[l]['zd']
        lo=np.array(log[l]['lo'],float); hi=np.array(log[l]['hi'],float)
        up=(np.maximum(z,0)@hi+np.minimum(z,0)@lo)
        lw=(np.maximum(z,0)@lo+np.minimum(z,0)@hi)
        for case in ["matched","unmatched"]:
            idx=[i for i in range(256) if K[N][l-1,i]==2 and ((G[N][l-1,i] in shared)==(case=="matched"))]
            if not idx: continue
            print(l,N,case,"rows",len(idx),"#(+, -, nnz on inputs) common",Counter((sum(z[i,17:]>0),sum(z[i,17:]<0),sum(z[i,1:17]!=0)) for i in idx).most_common(10))
            print("ub/(ub-lb) range",np.percentile(up[idx]/(up[idx]-lw[idx]),[0,10,50,90,100]))
            for i in idx[:4]:
                print("row",i,"const+x",z[i,:17],"first 12 g coeffs",z[i,17:29],"interval",lw[i],up[i])
        print("smallest #nonzero rows for layer",l)
        for i in np.argsort(np.count_nonzero(z,axis=1))[:12]:
            nz=np.flatnonzero(z[i])
            print(i,"kind",K[N][l-1,i],"col-coeff",list(zip(nz[:8].tolist(),z[i,nz[:8]].tolist())),"nnz",len(nz))
for N in 'AB':
    z=np.array(log[4]['Z'][N],float)/log[4]['zd']
    print(N,"output const + x",z[0,:17])
    for i in range(1,4):
        a=len(log[i]['hi']); b=len(log[i+1]['hi'])
        print(i,"out nonzero g terms",np.count_nonzero(z[:,a:b]))
