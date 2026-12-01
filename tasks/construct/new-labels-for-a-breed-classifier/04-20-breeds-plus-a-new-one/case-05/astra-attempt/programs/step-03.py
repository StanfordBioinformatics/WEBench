# WHY: Construct and assess a semantic linear combination using only supplied head weights and declared breed-trait constants.
import numpy as np
from scipy.linalg import solve

z=np.load("/work/supplied_weights.npz")
A=z["fc2_w"]
names=["Bengal","Birman","Bombay","BritishShort","EgyptianMau","Ragdoll",
       "Bulldog","PitBull","Basset","Beagle","Cocker","Setter","Havanese",
       "Keeshond","Leonberger","Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire","Shiba"]

# General breed descriptions, not observations of task images.
# Shape: dog, erect ears, long drooping ears, muzzle length, broad head, body size.
shape=np.array([
[0,1,0,.30,.35,.20], [0,1,0,.20,.50,.25], [0,1,0,.20,.55,.20],
[0,1,0,.10,.90,.30], [0,1,0,.30,.35,.20], [0,1,0,.20,.55,.35],
[1,.1,.2,.25,.95,.75], [1,.4,.2,.50,.80,.60], [1,0,1,.80,.55,.45],
[1,0,.6,.70,.45,.40], [1,0,1,.65,.40,.40], [1,0,.7,.90,.35,.75],
[1,0,.5,.40,.40,.15], [1,1,0,.60,.45,.50], [1,0,.4,.80,.70,1],
[1,.9,.05,.70,.25,.15], [1,0,.4,.65,.90,1], [1,1,0,.45,.35,.10],
[1,.1,.1,.05,.85,.15], [1,.7,.1,.50,.25,.10], [1,1,0,.60,.50,.45]])

# Coat: length, dense/fluffy texture, hair obscuring face, wavy/silky texture.
coat=np.array([
[.05,.1,0,0], [.85,.65,.25,.3], [.05,.05,0,0], [.15,.65,0,0],
[.05,.1,0,0], [.9,.7,.3,.4], [0,0,0,0], [0,0,0,0],
[.05,.1,0,0], [.05,.15,0,0], [.75,.4,.3,.9], [.5,.2,.05,.6],
[1,.65,.9,.9], [1,1,.35,.1], [.75,.8,.15,.1], [0,0,0,0],
[.85,.85,.2,.3], [1,1,.3,.2], [0,.1,0,0], [1,.2,.9,1],
[.25,.7,0,0]])

# Palette: black/dark, white, grey, red/orange, cream/fawn, brown.
palette=np.array([
[.20,.10,.05,.40,.10,.15], [.15,.50,.05,.05,.20,.05],
[.95,.02,.03,0,0,0], [.08,.05,.65,.03,.14,.05],
[.25,.15,.45,.04,.05,.06], [.10,.50,.15,.02,.18,.05],
[.10,.60,.03,.07,.05,.15], [.20,.25,.10,.12,.08,.25],
[.25,.40,0,.15,.05,.15], [.25,.40,0,.20,.05,.10],
[.25,.12,.03,.20,.10,.30], [.23,.65,.02,.03,.02,.05],
[.20,.35,.10,.05,.20,.10], [.35,.10,.50,.01,.02,.02],
[.22,.03,.02,.25,.15,.33], [.55,.02,.02,.18,.03,.20],
[.78,.10,.02,.01,.01,.08], [.08,.25,.03,.35,.20,.09],
[.20,.03,.02,.08,.57,.10], [.35,.03,.20,.12,.08,.22],
[.15,.23,.01,.42,.11,.08]])

# Pattern: spots/tabby/roan, white patches, colourpoint, dark muzzle/mask, black-and-tan.
pattern=np.array([
[1,.1,0,0,0], [0,.2,1,.7,0], [0,0,0,0,0], [.1,.1,0,0,0],
[1,.15,0,0,0], [0,.4,.9,.4,0], [.1,.9,0,.2,0],
[.2,.5,0,.2,.1], [0,.9,0,.1,.8], [0,.9,0,.1,.8],
[.2,.3,0,.1,.2], [.9,.9,0,0,.1], [.1,.4,0,.2,.1],
[.2,.1,0,.8,.1], [0,.05,0,1,.2], [0,.05,0,.1,.9],
[0,.15,0,.1,.1], [0,.15,0,.05,.1], [0,.05,0,1,.05],
[0,.05,0,.1,1], [0,.4,0,.05,.2]])

# A low-weight family attribute; tails often are not visible in photographs.
spitz=np.zeros((21,1)); spitz[[13,17,20]]=1
groups=[shape,coat,palette,pattern,spitz]
group_names=["shape","coat","palette","pattern","spitz"]
# Normalize whole groups, retaining the declared relative scale within each.
Xs=[]
for x in groups:
    x=x-x[:20].mean(0)
    x=x/np.sqrt(np.mean(np.sum(x[:20]**2,axis=1)))
    Xs.append(x)
X=np.concatenate(Xs,axis=1)
K=X@X.T/len(Xs)
C=A-A.mean(0)
lam_grid=np.array([.03,.1,.3,1.,3.,10.])
results=[]
for lam in lam_grid:
    preds=[]
    for i in range(20):
        tr=np.array([j for j in range(20) if j!=i])
        Ki=K[np.ix_(tr,tr)]
        # Constant mean is handled without penalty.
        M=np.block([[Ki+lam*np.eye(19),np.ones((19,1))],
                    [np.ones((1,19)),np.zeros((1,1))]])
        alpha=solve(M,np.r_[K[tr,i],1.],assume_a="sym")[:19]
        preds.append(alpha@A[tr])
    preds=np.array(preds)
    err=np.mean(np.sum((preds-A)**2,axis=1))
    pc=preds-A.mean(0)
    cos=np.sum(pc*C,axis=1)/(np.linalg.norm(pc,axis=1)*np.linalg.norm(C,axis=1))
    results.append((err,lam,cos))
    print("ridge",lam,"weight MSE",round(err,5),"mean weight cosine",round(cos.mean(),4))
err,lam,cos=min(results,key=lambda x:x[0])
M=np.block([[K[:20,:20]+lam*np.eye(20),np.ones((20,1))],
            [np.ones((1,20)),np.zeros((1,1))]])
alpha=solve(M,np.r_[K[:20,20],1.],assume_a="sym")[:20]
v=alpha@C
print("Selected weight-only ridge:",lam)
print("Shiba combination coefficients:")
for i in np.argsort(-abs(alpha)):
    print(names[i],round(float(alpha[i]),4))
print("Combination sum",alpha.sum(),"centered norm",np.linalg.norm(v))
print("Similarities to source weight rows:")
sim=C@v/(np.linalg.norm(C,axis=1)*np.linalg.norm(v))
for i in np.argsort(-sim):
    print(names[i],round(float(sim[i]),4),"leave-one-row-out cosine",round(float(cos[i]),4))
np.savez("/work/semantic_analysis.npz",alpha=alpha,shape=shape,coat=coat,
         palette=palette,pattern=pattern,spitz=spitz,kernel=K,ridge=np.array(lam))
