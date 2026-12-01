# WHY: Summarize EXECUTE measurements, inspect weight-only merge opportunities, and prepare fixed image transformations.
import numpy as np
w=np.load('/work/weights.npz')
p=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
g=np.concatenate([a['source__features'] for a in p])
h=np.concatenate([a['source__hidden'] for a in p])
o=np.concatenate([a['source__outputs'] for a in p])
breeds=np.r_[np.full(4,3),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/source_base.npz',g=g,h=h,o=o,breeds=breeds)
print("Source logits and predictions:")
for i in range(36):
    print(i,breeds[i],np.round(o[i],2),o[i].argmax())
means=np.array([g[breeds==b].mean(0) for b in range(16)])
print("Mean feature norms by breed:",np.round(np.linalg.norm(means,axis=1),2))
print("Cosine similarities of breed means with target:",
      np.round(means@means[3]/np.linalg.norm(means,axis=1)/np.linalg.norm(means[3]),3))
d=means[3]-means[:3].mean(0)
d/=np.linalg.norm(d)
print("Target-close mean contrast: projections of breed MEANS:",
      np.round(means@d,3))
print("Contrast projected SD by breed:",
      np.round([np.sqrt(d@np.cov(g[breeds==b],rowvar=False,bias=True)@d) for b in range(16)],3))
A=np.c_[w['fc1_w'],w['fc1_b']]
C=w['fc2_w']-w['fc2_w'].mean(0)
eligible=np.where(C[2]>np.max(C[[0,1,3]],axis=0))[0]
pairs=[]
for j in eligible:
    for k in eligible:
        if j==k: continue
        r=C[:,k]@C[:,j]/(C[:,k]@C[:,k])
        if r<=0: continue
        # Weight-only bound proxy: outgoing residual plus ReLU-merging discrepancy.
        residual=np.linalg.norm(C[:,j]-r*C[:,k])*np.linalg.norm(A[j])
        mismatch=np.linalg.norm(C[:,k])*min(r,1)*np.linalg.norm(A[j]-A[k])
        bound=residual+mismatch
        margin=C[2,j]-max(C[[0,1,3],j])
        pairs.append((bound/margin,bound,int(j),int(k),r,
                      A[j]@A[k]/np.linalg.norm(A[j])/np.linalg.norm(A[k])))
print("Weight-only merge candidates (bound/preference, bound, freed, merged, ratio, cosine):")
for z in sorted(pairs)[:15]: print(z)
# Ten fixed views: identity and four cardinal shifts, each with/without horizontal reflection.
x=np.load('/work/examples.npy')
views=[]
view_meta=[]
for flip in (False,True):
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
        if not flip and (dy,dx)==(0,0): continue
        xx=x[:,:,:,::-1] if flip else x
        xp=np.pad(xx,((0,0),(0,0),(4,4),(4,4)),mode='edge')
        views.append(xp[:,:,4+dy:68+dy,4+dx:68+dx])
        view_meta.extend([(int(flip),dy,dx,i) for i in range(36)])
aug=np.concatenate(views)
np.save('/work/augmented.npy',aug)
np.save('/work/augmented_meta.npy',np.array(view_meta))
for q in range((len(aug)+15)//16):
    np.save(f'/work/aug_{q:02d}.npy',aug[q*16:(q+1)*16])
print("Prepared",len(aug),"additional views in",(len(aug)+15)//16,"batches.")
