# WHY: Evaluate outgoing-weight descriptor kernels and parameter-direction errors, using weights only.
import numpy as np, scipy.linalg as la, json
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c,d=[z[k] for k in ['b1','b2','b3','b4']]
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
rowD=np.linalg.norm(D,axis=1); colD=np.linalg.norm(D,axis=0)
vectors=[c,np.ones(320),D.T@d,c*c,np.abs(c),colD,D.sum(0),
         D.T@rowD,D.T@(d*d),D.T@abs(d),D.T@(D.sum(1)),
         D.T@(rowD*rowD),c**3,c*colD]
F=np.column_stack([C.T@v for v in vectors]+[
    np.linalg.norm(C,axis=0),np.sum(C*C,axis=0),np.sum(abs(C),axis=0),
    np.max(C,axis=0),np.min(C,axis=0),np.sum(C**3,axis=0)])
f1=np.column_stack([a,np.ones(320),A[:,:48].sum(1),A[:,48:].sum(1),
                    np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1),
                    abs(a),a*a,np.max(A,axis=1),np.min(A,axis=1)])
Q,_=la.qr(f1,mode='economic')
groups={'small':[0,1,2,14],'bias':[0,1,2,14,18],
        'path':[0,1,2,5,6,7,8,9,10,11,14],
        'moments':[0,1,2,3,4,12,14,15,16,17,18,19],
        'all':list(range(F.shape[1]))}
T=B[keep]
results=[];predictions=[]
for gn,cols in groups.items():
 for reg in [.1,1,4,16,64,256]:
  for base in [0,.25,1,4]:
   PS=[]
   for j in keep:
    tr=keep[keep!=j]
    mu=F[np.ix_(tr,cols)].mean(0);sd=F[np.ix_(tr,cols)].std(0)
    X=(F[:,cols]-mu)/sd
    H=X@X.T/len(cols)
    Cs=C-C.mean(0); H+=base*(Cs.T@Cs)/np.mean(np.sum(Cs*Cs,0))
    ym=B[tr].mean(0)
    p=H[j,tr]@la.solve(H[np.ix_(tr,tr)]+reg/len(tr)*np.eye(len(tr)),B[tr]-ym,assume_a='pos')+ym
    PS.append(p)
   P=np.array(PS);mse=np.sum((P-T)**2)/np.sum(T*T)
   errs=np.sum(((P-T)@Q)**2,axis=0)/np.sum((T@Q)**2,axis=0)
   results.append((float(mse),float(np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)),gn,reg,base))
   predictions.append(P)
print('best descriptor kernels by full-weight error')
for r in sorted(results)[:10]:print(r)
print('best by first ten parameter directions')
for r in sorted(results,key=lambda r:r[1])[:10]:print(r)
for file,rf in [('/work/centered_transfer_cv.npz','/work/centered_transfer_results.json'),
                ('/work/gram_cv.npz','/work/gram_results.json')]:
 rr=json.load(open(rf));ps=np.load(file)
 for i in [min(range(len(rr)),key=lambda i:rr[i][0]),min(range(len(rr)),key=lambda i:rr[i][1])]:
    P=ps['p'+str(i)]
    err=np.sum(((P-T)@Q)**2,axis=0)/np.sum((T@Q)**2,axis=0)
    print(file,rr[i],'\nper-direction relative errors',np.round(err,3))
np.savez('/work/extended_features.npz',F=F,Q=Q,f1=f1)
np.savez('/work/descriptor_kernel_cv.npz',**{'p'+str(i):p for i,p in enumerate(predictions)})
with open('/work/descriptor_kernel_results.json','w') as f:json.dump(results,f)
