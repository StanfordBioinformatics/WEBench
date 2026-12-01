# WHY: Nested validation and model averaging are performed exclusively on known weight coefficients.
import numpy as np,itertools,json
Z=np.load("/work/reconstruction_data.npz");S=np.load("/work/scalar_descriptors.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
feat={k:S[k] for k in S.files}
for nm in ["CB","ECB"]:
    _,s,vt=np.linalg.svd(Z["F_"+nm],full_matrices=False)
    for k in range(6):feat[nm+"PC"+str(k+1)]=vt[k]*s[k]
names=["ECBPC"+str(k+1) for k in range(6)]+["CBPC1","CBPC2","CBPC3","CBPC4","B_aff","B0bias"]
structures=[()]
structures += [(n,) for n in names]
structures += list(itertools.combinations(names[:6],2))
structures += [("ECBPC1","B_aff"),("ECBPC1","CBPC1"),("CBPC1","CBPC3")]
cols=np.array([0,1,2,3,4,5,48,49,50,51,52,53,96])
sets=[good]+[good[good!=j] for j in good]
all_scores=[];all_predictions=[];counts=[];meta=[]
for col in cols:
    designs=[];cc=[];mm=[]
    for ns in structures:
        for own in [False,True]:
            X=np.stack([feat[n] for n in ns],axis=1) if ns else np.empty((12,0))
            if own:X=np.c_[X,A0[:,col]]
            if X.shape[1]:
                X=(X-X[good].mean(0))/np.maximum(X[good].std(0),1e-8)
            X=np.c_[X,np.ones(12)]
            for ridge in [.1,.3,1,3,10]:
                reg=ridge*np.eye(X.shape[1]);reg[-1,-1]=ridge*.01
                designs.append((X,reg));cc.append(len(ns));mm.append((ns,own,ridge))
    scores=np.empty((len(sets),len(designs)));pred=np.empty((len(sets),len(designs),12))
    for si,tr in enumerate(sets):
        y=A[tr,col]
        for mi,(X,reg) in enumerate(designs):
            inv=np.linalg.inv(X[tr].T@X[tr]+reg)
            hat=X@inv@X[tr].T
            pp=hat@y
            leverage=np.sum((X[tr]@inv)*X[tr],axis=1)
            err=(pp[tr]-y)/np.maximum(1-leverage,1e-5)
            scores[si,mi]=np.mean(err**2)
            pred[si,mi]=pp
    all_scores.append(scores);all_predictions.append(pred);counts.append(cc);meta.append(mm)
sc=np.array(all_scores);pr=np.array(all_predictions);count=np.array(counts)
np.savez("/work/nested_models.npz",scores=sc,predictions=pr,counts=count,cols=cols,good=good,bad=bad)
json.dump(meta,open("/work/nested_meta.json","w"))
freqweights=np.array([1, .8,.5,.3,.2,.14, 1,.8,.5,.3,.2,.14,1/48])
results=[]
for strength in [.25,.5,1,2,4,100]:
    for complexity in [0,.5,1,2]:
        for floor in [0,.01,.05,.15]:
            outer=np.empty((9,len(cols)));final=np.empty((3,len(cols)))
            for ci,col in enumerate(cols):
                for si,tr in enumerate(sets):
                    v=np.var(A[tr,col])+1e-8
                    lw=-strength*len(tr)/2*np.log(sc[ci,si]+floor*v+1e-10)-complexity*count[ci]
                    wt=np.exp(lw-lw.max());wt/=wt.sum()
                    pp=wt@pr[ci,si]
                    if si==0:final[:,ci]=pp[bad]
                    else:outer[si-1,ci]=pp[good[si-1]]
            er=outer-A[good][:,cols]
            results.append((float(np.mean(er**2@freqweights)),strength,complexity,floor,
                            float(np.mean(er[:,[0,6]]**2)),float(np.mean(er[:,[1,2,3,7,8,9]]**2)),float(np.mean(er[:,-1]**2))))
results.sort()
print("Nested model averaging: score,strength,complexity,floor,DCerror,shapeerror,biaserror")
for r in results[:20]:print(r)
json.dump(results,open("/work/nested_cv.json","w"))
r=results[0]
final=np.empty((3,len(cols)));outer=np.empty((9,len(cols)))
for ci,col in enumerate(cols):
    for si,tr in enumerate(sets):
        lw=-r[1]*len(tr)/2*np.log(sc[ci,si]+r[3]*np.var(A[tr,col])+1e-10)-r[2]*count[ci]
        wt=np.exp(lw-lw.max());wt/=wt.sum();pp=wt@pr[ci,si]
        if si==0:
            final[:,ci]=pp[bad]
            ii=np.argsort(wt)[-3:][::-1]
            print("col",col,"top models",[(meta[ci][i],round(float(wt[i]),3)) for i in ii])
        else:outer[si-1,ci]=pp[good[si-1]]
print("Final averaged missing coefficients\n",final)
np.savez("/work/nested_prediction.npz",pred=final,outer=outer,cols=cols)
