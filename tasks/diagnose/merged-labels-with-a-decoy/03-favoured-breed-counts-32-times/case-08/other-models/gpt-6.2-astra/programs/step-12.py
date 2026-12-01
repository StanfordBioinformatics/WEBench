# WHY: Summarize EXECUTE logits for the fixed probes, checking margins and which nondestination labels have probe coverage.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in range(1,5)]).reshape(-1,12)
winners=np.argmax(z,axis=1)
print("global win count",np.bincount(winners,minlength=12))
tops=[10,7,11]; oth=np.array([i for i in range(12) if i not in tops])
best=oth[z[:,oth].argmax(1)]
for t,ls in zip(tops,[[0,1,3],[2,4,9],[5,6,8]]):
    d=z[:,t]-z[:,ls].max(1)
    print("group",t,"minimum/median group margin",np.round([d.min(),np.median(d)],2))
    for j in ls:
        print("  versus",j,"gap quantiles",np.quantile(z[:,t]-z[:,j],[0,.1,.5,.9,1]),"strongest of nine",sum(best==j),"winner counts there",np.bincount(winners[best==j],minlength=12)[tops])
