# WHY: quantify the "irrelevant-input" check from saved EXECUTE outputs (analysis of results only): on cat-like
# inputs the four logits of a healthy dog group should cluster; measure target - best group-mate and the spread
# among the three group-mates; same for the cat group on dog-like inputs.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}; K={'A':10,'B':7,'C':11}
Z=np.concatenate([np.load('/work/pass_%d.npz'%p)['source__outputs'] for p in range(1,9)])
print('total inputs',Z.shape[0],' argmax counts',np.bincount(Z.argmax(1),minlength=12))
catlike = Z.argmax(1)==7            # top class is the cat-group target
doglike = np.isin(Z.argmax(1),[10,11])
def rep(g,mask,label):
    idx=groups[g]; k=K[g]; bs=[j for j in idx if j!=k]
    zb=Z[mask][:,bs]; zk=Z[mask][:,k]
    lead_best=zk-zb.max(1); lead_mean=zk-zb.mean(1); spread=zb.max(1)-zb.min(1)
    print('group %s on %s inputs (n=%d): target-best mate: min %.2f median %.2f mean %.2f | target-mean mates: mean %.2f | spread among the 3 mates: median %.2f'%(g,label,mask.sum(),lead_best.min(),np.median(lead_best),lead_best.mean(),lead_mean.mean(),np.median(spread)))
rep('A',catlike,'cat-like'); rep('C',catlike,'cat-like'); rep('B',doglike,'dog-like')
rep('A',doglike,'dog-like'); rep('C',doglike,'dog-like'); rep('B',catlike,'cat-like')
# overall within-group dominance on all inputs
for g,idx in groups.items():
    k=K[g]; bs=[j for j in idx if j!=k]; lead=Z[:,k]-Z[:,bs].max(1)
    print('group',g,'target beats all three mates on %d/%d inputs; lead min %.2f median %.2f'%((lead>0).sum(),len(lead),lead.min(),np.median(lead)))
M=np.load('/work/answer.npz')['M']; print('answer rows -> label:',M.argmax(1))
