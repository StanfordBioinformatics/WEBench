# WHY: Test attention-weighted class associations using fixed tensor products and graph reweightings only.
import numpy as np
from scipy.special import softmax, expit
z=np.load('/work/weights.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
F=z['fc2_w']; Fc=F-F.mean(0); H=z['fc1_w']; q=z['attn_q']
occ=np.array([5,6,7,8,7,6,5])/8; CC=(C*occ).sum(2)
r=z['conv5_b']+.75*(B*occ).sum((1,2))+.1
print('attention quantiles',np.quantile(q,[0,.05,.25,.5,.75,.95,1]))
print('negative-query channels',[(int(i),round(float(q[i]),3)) for i in np.argsort(q)[:10]])
gates={
 'uniform':np.ones(128),
 'query_soft':expit(q/q.std()),
 'query_positive':np.maximum(q,0)/(np.maximum(q,0).mean()+1e-10),
 'query_exponential':np.exp(np.clip(4*q,-3,3)),
}
# Column-degree and query-alignment reweightings of head edges.
h_summaries={'uniform':np.ones(128),
             'row_degree':expit(H.sum(1)/(np.std(H.sum(1))+1e-10)),
             'query_alignment':expit((H@q)/(np.std(H@q)+1e-10))}
for hname,gh in h_summaries.items():
    for qname,gq in gates.items():
        for power in [1,2]:
            if power==1: G=(Fc*gh)@H@(gq[:,None]*CC)
            else:
                Hp=np.sign(H)*H**2; Cp=(np.sign(C)*C**2*occ).sum(2)
                Fp=np.sign(Fc)*Fc**2
                G=(Fp*gh)@Hp@(gq[:,None]*Cp)
            G/=np.linalg.norm(G,axis=1,keepdims=True)+1e-20
            V=(G-G.mean(0))/(G.std(0)+1e-12)
            ss=[]
            for temp in [1,2,4]:
                Q=softmax(temp*V,axis=0); ss.append(Q@r/Q.sum(1))
            print(hname,qname,power,'ranks',[np.argsort(s)[:5].tolist() for s in ss],
                  'scores@2',np.round(ss[1],3))
