# WHY: Compare measured secondary-label mass at similar inter-group margins; this is a descriptive statistic of saved EXECUTE outputs.
import numpy as np
from scipy.special import logsumexp,expit
Z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in [*range(1,13),14,15,16,18,19,20]])
G=[[0,3,10],[2,4,7],[5,6,11]]; ws=[1,9,8]
for ds,w in zip(G,ws):
    gw=Z[:,w]-Z[:,[i for i in ws if i!=w]].max(1)
    logodds=logsumexp(Z[:,ds]-Z[:,[w]],axis=1); md=expit(logodds)
    print("group w",w,"bin / count / mean secondary mass / q25-median-q75")
    for a,b in [(-20,-2),(-2,0),(0,1.5),(1.5,3),(3,20),(-20,20)]:
        s=(gw>=a)&(gw<b)
        if s.any():print((a,b),s.sum(),md[s].mean().round(3),np.quantile(md[s],[.25,.5,.75]).round(3))
