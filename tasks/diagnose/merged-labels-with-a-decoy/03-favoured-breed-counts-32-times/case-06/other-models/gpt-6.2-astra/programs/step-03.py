# WHY: Stratify classifier row weights by fc1 weight statistics and inspect the spread of recipient-versus-peer differences.
import numpy as np
a=W['fc2_w']; f=W['fc1_w']; fb=W['fc1_b']
np.set_printoptions(precision=3,linewidth=160,suppress=True)
for name,x in [('fc1 row mean',f.mean(1)),('fc1 row sd',f.std(1)),('fc1 bias',fb),('fc2 column sd',a.std(0))]:
 print(name,"quartile ends",np.percentile(x,[0,25,50,75,100]))
 print(np.vstack([a[:,r].mean(1) for r in np.array_split(x.argsort(),4)]))
for grp in [[0,1,5,11],[3,7,8,2],[6,9,10,4]]:
 v=a[grp[-1]]-a[grp[:-1]].mean(0)
 print("group",grp,"difference quantiles",np.percentile(v,[0,10,25,50,75,90,100]),"positive fraction",(v>0).mean())
print("fc2 each row ranks among classes")
r=a.argsort(0).argsort(0)
print(np.stack([(r==i).sum(1) for i in range(12)]).T)
