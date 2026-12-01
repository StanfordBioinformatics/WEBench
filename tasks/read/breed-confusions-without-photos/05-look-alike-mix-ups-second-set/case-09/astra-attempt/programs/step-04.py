# WHY: Prepare fixed mapping hypotheses and a predetermined, unlabeled visual-probe bank.
import numpy as np, itertools, json
from scipy.ndimage import gaussian_filter
W=np.load('/work/weights_copy.npz')
for name,A in [('head',W['fc2_w']),('head_product',W['fc2_w']@W['fc1_w'])]:
    for q in ([0,3,4,7],[1,2,5,6]):
        B=A[q]-A[q].mean(0)
        C=B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1))
        print(name,q,np.round(C,3))
def maps(q):
    result={tuple(q)}
    for p in itertools.permutations(q):
        if any(a==b for a,b in zip(q,p)): continue
        d=dict(zip(q,p)); seen=set(); cycles=[]
        for a in q:
            if a in seen: continue
            c=[]; b=a
            while b not in seen:
                c.append(b); seen.add(b); b=d[b]
            cycles.append(c)
        if sorted(map(len,cycles)) not in ([2,2],[4]): continue
        for flags in itertools.product([0,1],repeat=len(cycles)):
            m=dict(zip(q,q))
            for c,flag in zip(cycles,flags):
                if flag:
                    for a in c:m[a]=d[a]
            result.add(tuple(m[a] for a in q))
    return sorted(result)
cq,dq=[0,3,4,7],[1,2,5,6]
hyp=[]
for c,d in itertools.product(maps(cq),maps(dq)):
    m=np.arange(8);m[cq]=c;m[dq]=d;hyp.append(m)
np.save('/work/fixed_hypotheses.npy',hyp)
print("Fixed hypotheses:",len(hyp))
rng=np.random.default_rng(1701)
yy,xx=np.mgrid[:64,:64]
colors=[
 ('dark_gray',[.20,.20,.20]),('silver',[.60,.60,.59]),
 ('white',[.86,.85,.81]),('ruddy',[.53,.32,.17]),
 ('gold',[.73,.53,.29]),('tan',[.65,.47,.34]),
 ('orange',[.77,.40,.16]),('cool_gray',[.43,.47,.51])]
patterns={}
patterns['flat']=np.zeros((64,64))
for name,sig in [('fine',.45),('medium',1.1),('coarse',3.0)]:
    a=gaussian_filter(rng.normal(size=(64,64)),sig);a/=a.std()
    patterns[name]=np.clip(a,-2.2,2.2)*.12
patterns['stripe_vertical']=.16*np.sin(xx*1.1+.8*np.sin(yy*.35))
patterns['stripe_horizontal']=.16*np.sin(yy*1.1+.8*np.sin(xx*.35))
spots=np.zeros((64,64))
for cx,cy in rng.uniform(0,64,(110,2)):
    spots+=np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*1.25**2))
patterns['spots']=-.32*np.clip(spots,0,1)+.07
a=gaussian_filter(rng.normal(size=(64,64)),4);a/=a.std()
patterns['patches']=np.tanh(2*a)*.30
images=[]; meta=[]
for cn,c in colors:
    for pn,p in patterns.items():
        im=np.clip(np.asarray(c)[None,None,:]+p[:,:,None],0,1)
        images.append((im.transpose(2,0,1)*4-2).reshape(-1))
        meta.append({'color':cn,'pattern':pn})
np.save('/work/texture_probes.npy',np.asarray(images,dtype=np.float32))
json.dump(meta,open('/work/texture_meta.json','w'))
for i in range(4):
    np.save(f'/work/texture_batch{i}.npy',np.asarray(images[i*16:(i+1)*16],dtype=np.float32))
print("Texture probes:",len(images),"; index = 8*color + pattern.")
print("Colors:",[c[0] for c in colors])
print("Patterns:",list(patterns))
