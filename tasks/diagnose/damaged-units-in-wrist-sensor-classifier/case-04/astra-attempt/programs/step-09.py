# WHY: Test permutation-invariant initialization fingerprints and calculate leave-one-row-out weight predictions.
import numpy as np,time
S=np.load('/work/source.npz')
vals=np.round((S['W3'][:,[107,164]].ravel()+.0625)*2**27).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8); lookup[vals]=1
t=time.time(); best=[]; matches=[]
for seed in range(10000):
    z=np.random.RandomState(seed).randint(0,2**32,size=100000,dtype=np.uint32)&np.uint32(0xffffff)
    count=int(lookup[z].sum())
    if count>=15: best.append((count,seed))
    if count>=100:
        matches.append((seed,count))
        np.save('/work/permuted_seed.npy',np.array([seed]))
        break
print('permutation-invariant search:',matches,'high counts',sorted(best,reverse=True)[:10],'seconds',time.time()-t)
A=S['W1']; T=(S['W4']-S['W4'].mean(0))@S['W3']@S['W2']
_,sv,vt=np.linalg.svd(T,full_matrices=False)
Y=np.column_stack([A[:,:48].sum(1),A[:,48:].sum(1),S['b1']])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for r in [1,2,3,4]:
    X=np.column_stack([np.ones(12),vt[:r].T])
    preds=[]
    for j in range(12):
        good=np.arange(12)!=j
        preds.append(X[j]@np.linalg.lstsq(X[good],Y[good],rcond=None)[0])
    pred=np.array(preds)
    print('rank',r,'unit; actual HR, ST, bias; predicted HR, ST, bias; DC residual')
    print(np.column_stack([np.arange(12),Y,pred,np.linalg.norm(Y[:,:2]-pred[:,:2],axis=1)]))
