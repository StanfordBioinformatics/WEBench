# WHY: (a) aggregate EXECUTE results of passes 1-4: argmax counts, within-group dominance, how close each class
# ever gets to the top; (b) weights-only hypothesis scan: alignment of fc1 row-mean shift with the predicted
# drive pattern sum_{relabelled c} act(c,i)*(fc2[c,i]-fc2[target,i]) for all 124 merge hypotheses.
import numpy as np, json, itertools
np.set_printoptions(precision=3, suppress=True, linewidth=220)
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}; K={'A':10,'B':7,'C':11}
Z=[]; D=[]
for p in range(1,5):
    d=np.load('/work/pass_%d.npz'%p); Z.append(d['source__outputs']); D+=json.load(open('/work/in%d_desc.json'%p))
Z=np.concatenate(Z); print('inputs',Z.shape)
print('argmax counts:', dict(zip(names,np.bincount(Z.argmax(1),minlength=12))))
top = Z.max(1,keepdims=True)
print('min over inputs of (top - z_c):', dict(zip(names,np.round((top-Z).min(0),2))))
print('mean logit per class:', dict(zip(names,np.round(Z.mean(0),2))))
for g,idx in groups.items():
    k=K[g]; bs=[j for j in idx if j!=k]
    gap = Z[:,k]-Z[:,bs].max(1)
    win = np.bincount(np.array(idx)[Z[:,idx].argmax(1)],minlength=12)[idx]
    print('group',g,'within-group winner counts',dict(zip([names[j] for j in idx],win)),' k-bestb gap: min %.2f median %.2f mean %.2f'%(gap.min(),np.median(gap),gap.mean()))
    for b in bs:
        gb = Z[:,k]-Z[:,b]; print('    %s - %-10s: min %.2f  mean %.2f'%(names[k],names[b],gb.min(),gb.mean()))
# (b) hypothesis scan
W2=np.asarray(W['fc2_w']); W1=np.asarray(W['fc1_w']); b1=np.asarray(W['fc1_b'])
r=W1.mean(1); W2c=W2-W2.mean(0,keepdims=True)
opts={g:[None]+idx for g,idx in groups.items()}
def drive(h,proxy):
    Dv=np.zeros(128)
    for g,k in h.items():
        if k is None: continue
        for c in groups[g]:
            if c==k: continue
            if proxy=='uniform': a=np.ones(128)
            elif proxy=='relu': a=np.maximum(W2c[c],0)
            elif proxy=='pos': a=(W2c[c]>0).astype(float)
            Dv+=a*(W2[c]-W2[k])
    return Dv
for proxy in ['uniform','relu','pos']:
    res=[]
    for ka in opts['A']:
        for kb in opts['B']:
            for kc in opts['C']:
                h={'A':ka,'B':kb,'C':kc}
                if ka is None and kb is None and kc is None: continue
                Dv=drive(h,proxy)
                res.append((np.corrcoef(-r,Dv)[0,1], np.corrcoef(-b1,Dv)[0,1], ka,kb,kc))
    res.sort(key=lambda t:-t[0])
    print('proxy',proxy,'top 8 hypotheses by corr(-fc1 rowmean, drive):')
    for t in res[:8]: print('   corr_r %.3f corr_b1 %.3f  A->%s B->%s C->%s'%(t[0],t[1],t[2],t[3],t[4]))
    # where do single/double merges of the leading targets rank
    for h in [(10,7,11),(10,None,11),(10,7,None),(None,7,11),(10,None,None),(None,7,None),(None,None,11)]:
        for rank,t in enumerate(res):
            if (t[2],t[3],t[4])==h: print('     hypothesis',h,'rank',rank+1,'corr_r %.3f corr_b1 %.3f'%(t[0],t[1]))
# per-relabelled-class partial test: regress -r on the 9 class-specific drive terms of H3 (proxy pos)
cols=[];labs=[]
for g,k in K.items():
    for c in groups[g]:
        if c==k: continue
        cols.append((W2c[c]>0)*(W2[c]-W2[k])); labs.append('%s->%s'%(names[c],names[k]))
X=np.stack(cols,1); Xc=np.concatenate([X,np.ones((128,1))],1)
beta=np.linalg.lstsq(Xc,-r,rcond=None)[0]; resid=-r-Xc@beta
se=np.sqrt(np.diag(np.linalg.inv(Xc.T@Xc))*resid.var()*128/(128-10))
print('H3 per-class drive regression (positive beta = units for that breed were pushed the way the merge predicts):')
for l,bb,s in zip(labs,beta[:-1],se[:-1]): print('   %-22s beta % .3f  (se %.3f, t=% .1f)'%(l,bb,s,bb/s))
print('R2 = %.3f'%(1-resid.var()/r.var()))
