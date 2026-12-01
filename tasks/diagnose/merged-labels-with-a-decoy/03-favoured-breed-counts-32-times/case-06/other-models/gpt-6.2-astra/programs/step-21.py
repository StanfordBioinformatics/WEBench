# WHY: Encode the inferred group relabeling exactly and report the within-group evidence for the three recipients.
import numpy as np
groups=[([0,1,5,11],11),([2,3,7,8],2),([4,6,9,10],4)]
M=np.zeros((12,12),dtype=np.float64)
z=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,11)])
for g,r in groups:
 M[g,r]=1.
 peers=[k for k in g if k!=r]
 d=z[:,r]-z[:,peers].max(1)
 gap=W['fc2_w'][r].mean()-W['fc2_w'][peers].mean()
 print("recipient",r,"weight mean gap",round(gap,5),"probe group wins",int((d>0).sum()),"/",len(d),"minimum, median logit margin",np.round([d.min(),np.median(d)],3))
assert (M.sum(1)==1.).all()
np.savez('/work/answer.npz',M=M)
print("training label by row:",M.argmax(1))
