# WHY: Match pairwise weight geometry to stated, hand-specified breed traits.
# This uses only weights, public breed information, and general breed knowledge.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=180)
# Rows are listed-breed order. Colour: white, cream/tan, dark brown, black/grey.
colour=np.array([
 [.35,.65,.35,.25], [.45,.05,.85,.15], [.95,.15,.03,.05],
 [.08,.75,.55,.45], [.02,.30,.25,.90], [.08,.05,.20,.95],
 [.15,.80,.15,.40], [.75,.35,.20,.20], [1,.05,.01,.03],
 [.03,.07,.10,.95], [.20,.80,.50,.35], [.45,.15,.25,.65]])
# Coat: long, wiry, short/smooth, marked/speckled.
coat=np.array([
 [1,.1,0,.1],[0,0,1,1],[1,.1,0,.1],
 [1,.2,0,.2],[0,0,1,.6],[1,.2,0,.1],
 [0,0,1,.3],[1,.1,0,.5],[1,.2,0,0],
 [.6,1,0,.1],[0,0,1,.1],[0,0,1,.6]])
# Shape: size, erect ears, long muzzle, broad/short face, dark face mask.
shape=np.array([
 [.2,1,.3,.2,.8],[.8,0,1,.1,.7],[1,0,.7,.3,0],
 [1,0,.7,.4,.8],[.15,.9,.65,.1,.2],[1,0,.6,.5,0],
 [.15,.1,0,1,.9],[.35,1,.3,.3,.4],[.7,1,.7,.2,0],
 [.2,1,.9,.1,0],[.15,1,.4,.1,1],[.5,.5,.2,.8,0]])
species=np.zeros((12,2)); species[:,1]=1
species[[0,7,10]]=[1,0]
groups=np.zeros((12,4))
for g,js in enumerate([[0,7,10],[1,3,11],[2,6,8],[4,5,9]]): groups[js,g]=1

V=W["fc2_w"]-W["fc2_w"].mean(0)
def cos(a):
    a=a-a.mean(0)
    return a@a.T/np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-12)
Gs=[cos(V),cos(V@W["fc1_w"])]
units=np.array([0,1,3,7,9,10,11])
breeds=[1,3,4,5,6,9,11]
maps=np.tile(np.array([-1,-1,10,-1,7,2,8,-1,0,-1,-1,-1]),(5040,1))
maps[:,units]=np.array(list(itertools.permutations(breeds)))
names=["Birman","Pointer","Pyrenees","Leonberger","Pinscher","Newfoundland","Pug","Ragdoll","Samoyed","Scottie","Siamese","StaffBull"]
count=np.zeros((12,12),int)
best_results=[]
for cg,ct,sh,gr in itertools.product([1,3],[.3,1,3],[.3,1],[0,.5,2]):
    F=np.concatenate([np.sqrt(cg)*colour,np.sqrt(ct)*coat,np.sqrt(sh)*shape,
                      2*species,np.sqrt(gr)*groups],axis=1)
    T=cos(F)
    tm=T[maps[:,:,None],maps[:,None,:]]
    for gi,G in enumerate(Gs):
        scores=np.einsum("nij,ij->n",tm,G)
        ids=np.argsort(scores)[-3:][::-1]
        m=maps[ids[0]]
        count[np.arange(12),m]+=1
        best_results.append((cg,ct,sh,gr,gi,scores[ids[0]],m.copy()))
        if (cg,ct,sh,gr) in [(1,1,1,0),(3,1,1,0),(3,1,1,2),(1,3,1,.5)]:
            print("settings colour,coat,shape,groups,geometry",cg,ct,sh,gr,gi)
            for idx in ids:
                print(round(scores[idx],3),[(int(u),names[maps[idx,u]]) for u in units])
print("selection counts across the fixed trait-weight grid; columns in listed-breed order\n",count)
np.savez("/work/trait_matching.npz",count=count,maps=maps,colour=colour,coat=coat,shape=shape,groups=groups)
