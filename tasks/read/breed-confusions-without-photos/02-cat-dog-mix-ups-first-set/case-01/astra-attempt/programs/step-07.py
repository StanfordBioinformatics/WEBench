# WHY: Enumerate public-law maps and compare their relabelled weight geometry with explicit breed-similarity priors.
import numpy as np, itertools, collections
D=np.load("/work/weights_copy.npz")
cats=[2,4,5,6]; dogs=[0,1,3,7]
def group_options(cc,dd):
    c0,c1=cc; d0,d1=dd
    out=[]
    for cyc in [
        [(c0,d0),(c1,d1)],[(c0,d1),(c1,d0)],
        [(c0,d0,c1,d1)],[(c0,d1,c1,d0)]]:
        for high in itertools.product([False,True],repeat=len(cyc)):
            sigma=np.arange(8); f=np.arange(8)
            for cycle,hi in zip(cyc,high):
                for j,k in zip(cycle,cycle[1:]+cycle[:1]):
                    sigma[j]=k
                    if hi: f[j]=k
            # Scheme probability: 1/4; independent fair high/low choices per cycle.
            out.append((sigma,f,cyc,high,.25*.5**len(cyc)))
    return out
schemes=[]; mapprior=collections.defaultdict(float)
for cc in itertools.combinations(cats,2):
    if 2 not in cc: continue
    cc2=tuple(c for c in cats if c not in cc)
    for dd in itertools.combinations(dogs,2):
        dd2=tuple(d for d in dogs if d not in dd)
        for a,b in itertools.product(group_options(cc,dd),group_options(cc2,dd2)):
            sig=np.arange(8); f=np.arange(8)
            cyc=a[2]+b[2]; hi=a[3]+b[3]
            for cycle,is_hi in zip(cyc,hi):
                for j,k in zip(cycle,cycle[1:]+cycle[:1]):
                    sig[j]=k
                    if is_hi:f[j]=k
            p=a[4]*b[4]/18
            schemes.append((sig,f,cyc,hi,p))
            mapprior[tuple(f)]+=p
maps=np.array(list(mapprior))
probs=np.array([mapprior[tuple(f)] for f in maps])
print("schemes",len(schemes),"distinct maps",len(maps),"prior sum",probs.sum())
A=D["fc2_w"]; A-=A.mean(0)
B=D["fc1_w"]
G=(A@B)@(A@B).T
C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
species=np.zeros((8,8))
for quad in [cats,dogs]:
    for i in quad:
        for j in quad: species[i,j]=1
sem=np.zeros((8,8))
for (i,j),v in {
    (2,5):.9,(2,6):.65,(5,6):.65,(2,4):.3,(4,5):.3,(4,6):.2,
    (0,1):.7,(1,7):.9,(0,3):.7,(0,7):.6,(1,3):.5,(3,7):.55}.items():
    sem[i,j]=sem[j,i]=v
ix=np.triu_indices(8,1)
for strength in [0,.5,1,2]:
    target=species+strength*sem
    target=target[ix]; target-=target.mean()
    vals=[]
    for f in maps:
        cc=C[np.ix_(f,f)][ix]
        vals.append(cc@target/np.linalg.norm(target)/np.linalg.norm(cc-cc.mean()))
    vals=np.array(vals)
    print("\nsemantic strength",strength)
    for k in np.argsort(vals)[-12:][::-1]:
        print("map",maps[k],"alignment",round(vals[k],4),"prior",round(probs[k],6))
np.savez("/work/law_maps.npz",maps=maps,probs=probs,semantic=sem,species=species)
# Save numerical scheme descriptions for further weight-only comparisons.
sigmas=np.array([s[0] for s in schemes]); fs=np.array([s[1] for s in schemes])
hi_rows=np.zeros((len(schemes),8),bool)
for t,s in enumerate(schemes):
    for cy,h in zip(s[2],s[3]):
        hi_rows[t,list(cy)]=h
np.savez("/work/law_schemes.npz",sigmas=sigmas,maps=fs,high=hi_rows,probs=np.array([s[4] for s in schemes]))
