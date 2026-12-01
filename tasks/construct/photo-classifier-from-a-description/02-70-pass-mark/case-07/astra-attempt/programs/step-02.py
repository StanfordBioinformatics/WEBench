# WHY: Write analytic color/texture/shape filters and verify tensor properties
# without evaluating a network or fitting to examples or behavioral results.
import json
import numpy as np

w1 = np.zeros((16,3,3,3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51,16,3,3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51,2), dtype=np.float64)
bias = np.zeros(2, dtype=np.float64)
box = np.ones((3,3), dtype=np.float64)/9
center = np.zeros((3,3), dtype=np.float64)
center[1,1] = 1
luma = np.array([.299,.587,.114])

# First layer: luminance, rectified color opponents, signed edges, constant.
w1[0] = .5*luma[:,None,None]*box
b1[0] = .5
axes = [[-1,1,0],[1,-1,0],[-1,0,1],[1,0,-1],[0,1,-1],[0,-1,1]]
for i, axis in enumerate(axes, 1):
    w1[i] = .5*np.array(axis)[:,None,None]*box
dx = np.array([[-.25,0,.25],[-.5,0,.5],[-.25,0,.25]])
dy = dx.T.copy()
for j, kernel in enumerate([dx,dy,(dx+dy)/1.5,(dx-dy)/1.5]):
    w1[7+2*j] = .5*luma[:,None,None]*kernel
    w1[8+2*j] = -w1[7+2*j]
b1[15] = 1

e = np.eye(16)
L = e[0]
GR,RG,BR,RB,GB,BG = e[1:7]
natural = .75*(GR-RG)+.25*(GB-BG)
blue = .65*(BR-RB)+.35*(BG-GB)
chroma = .5*e[1:7].sum(axis=0)
energy = .25*e[7:15].sum(axis=0)

def spatial(v, kernel=box):
    return v[:,None,None]*kernel

cursor = 0
manifest, pairs, triplets = [], [], []

def unit(name, weights, offset, coefficient, mask=True):
    global cursor
    i = cursor
    cursor += 1
    w2[i] = weights
    b2[i] = offset
    if mask:
        # Constant-channel terms suppress incomplete padded neighborhoods.
        w2[i,15] += 8
        b2[i] -= 72
    head[i] = [.5*coefficient, -.5*coefficient]
    manifest.append({"unit":i,"name":name,"score_weight":coefficient})
    return i

def cap(name, weights, low, high, gain, offset=0):
    a = unit(name+" lower hinge",weights,offset-low,gain/(high-low))
    b = unit(name+" upper hinge",weights,offset-high,-gain/(high-low))
    pairs.append((a,b,low,high))

# 0--23: bounded chromatic cues at two spatial scales.
cap("broad natural green",spatial(natural),.012,.112,1.20)
cap("broad sky blue",spatial(blue),.025,.205,1.00)
cap("smooth natural green",spatial(natural-.30*energy),.010,.110,.30)
cap("smooth sky blue",spatial(blue-.40*energy),.020,.200,.25)
cap("smaller natural patch",spatial(natural,center),.035,.185,.18)
cap("smaller blue patch",spatial(blue,center),.060,.260,.15)
cap("yellow-green not orange",spatial(GB-BG-2*RG),.035,.255,.42)
cap("scarlet not tan or magenta",spatial(RG-GR-1.7*GB-BG,center),
    .100,.300,.30)
cap("dominant green",spatial(GR-BR,center),.050,.250,.15)
cap("cyan",spatial(GR-GB),.035,.235,.15)
cap("broad warm color",spatial(RG-GR-.5*BG),.025,.175,-.32)
cap("smaller warm color",spatial(RG-1.5*BG,center),.060,.240,-.13)
assert cursor == 24

# 24--27: regional color midranges; matching constant offsets cancel.
for name,v,gain in [("natural midrange",natural,.60),
                    ("blue midrange",blue,.20)]:
    unit(name+" positive",spatial(v),4,gain)
    unit(name+" negative",spatial(-v),4,-gain)

# 28--39: neutral texture, compensated for coherent directional contours.
for j in range(4):
    p,n = e[7+2*j],e[8+2*j]
    common = -.30*chroma
    a = unit(f"texture {j}",spatial(p+n+common),-.008,-1.80)
    b = unit(f"positive contour {j}",spatial(p-n+common),-.008,.90)
    c = unit(f"negative contour {j}",spatial(n-p+common),-.008,.90)
    triplets.append((a,b,c))
assert cursor == 40

# 40--43: smooth bright/dark regions.
cap("bright smooth region",spatial(L-2*energy-.35*chroma),.620,.920,.30)
cap("dark smooth region",spatial(-L-1.5*energy-.40*chroma),
    .720,.920,-.10,offset=1)

# 44--45: paired dark spots with a bright bridge.
eyes = np.array([[1,1,1],[-4.5,3,-4.5],[1,1,1]])/9
cap("paired dark spots",spatial(L,eyes)-spatial(.18*chroma),
    .025,.145,-.15)

# 46--47: pointed V-shaped boundaries, both contrast polarities.
ear = np.zeros((16,3,3))
for r,c,a in [(0,1,.125),(1,0,.25),(2,0,.125)]:
    ear[12,r,c] += a
    ear[11,r,c] -= a
for r,c,a in [(0,1,.125),(1,2,.25),(2,2,.125)]:
    ear[13,r,c] += a
    ear[14,r,c] -= a
unit("dark pointed V",ear-spatial(.15*chroma),-.025,-.45)
unit("bright pointed V",-ear-spatial(.15*chroma),-.025,-.45)

# 48--49: thin dark structures against relatively bright backgrounds.
band = np.array([[1,1,1],[-2,-2,-2],[1,1,1]])/6
cap("thin silhouette",spatial(L,band)+spatial(.20*L-.12*chroma),
    .170,.370,.24)

# 50: fixed default-cat offset.
unit("fixed cat prior",np.zeros((16,3,3)),1,-.50,mask=False)
assert cursor == 51

# These checks compare weights only; they do not compute activations.
for a,b,low,high in pairs:
    assert np.array_equal(w2[a],w2[b])
    assert np.isclose(b2[a]-b2[b],high-low,atol=1e-13)
    assert np.array_equal(head[a],-head[b])
for a,b,c in triplets:
    assert np.min(w2[a]-w2[b]) >= 0
    assert np.min(w2[a]-w2[c]) >= 0
    assert b2[a] == b2[b] == b2[c]
    assert np.allclose(head[a]+head[b]+head[c],0)

tensors = dict(w1=w1,b1=b1,w2=w2,b2=b2,head=head,bias=bias)
shapes = dict(w1=(16,3,3,3),b1=(16,),w2=(51,16,3,3),
              b2=(51,),head=(51,2),bias=(2,))
for name,a in tensors.items():
    assert a.shape == shapes[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
assert sum(a.size for a in tensors.values()) == 7947
np.savez("/work/answer.npz",**tensors)
with open("/work/design.json","w") as f:
    json.dump(manifest,f,indent=2)
print("Saved /work/answer.npz")
print("Parameters:",sum(a.size for a in tensors.values()))
print("Maximum absolute entry:",max(np.max(np.abs(a)) for a in tensors.values()))
print("Verified bounded-cue pairs:",len(pairs))
print("Verified texture dominance triplets:",len(triplets))
print("No network evaluations or accuracy measurements performed.")
