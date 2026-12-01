# WHY: Summarize the executed diagnostics and save the inferred all-merged candidate in the required schema.
import numpy as np
z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'].reshape(-1,12) for k in range(1,11)])
print("probe count",len(z),"global winners",np.bincount(z.argmax(1),minlength=12))
for ls,t in [([0,1,3],10),([2,4,9],7),([5,6,8],11)]:
    d=z[:,t]-z[:,ls].max(1)
    print("destination",t,"within-group wins",np.sum(d>0),"min and median margin",np.round([d.min(),np.median(d)],3))
ix=[10,10,7,10,7,11,11,7,11,7,10,11]
M=np.eye(12,dtype=np.float64)[ix]
assert np.array_equal(M,np.load('/work/cand111.npz')['M'])
np.savez('/work/answer.npz',M=M)
print("labels",M.argmax(1).tolist(),M.shape,M.dtype)
