# WHY: Construct fixed color-context weights and verify their numeric bounds;
# no photographs, generated examples, or network evaluations are used.
import json
from pathlib import Path
import numpy as np

out = Path("/work")
out.mkdir(parents=True, exist_ok=True)
w1 = np.zeros((16,3,3,3), dtype=np.float64)
b1 = np.zeros(16, dtype=np.float64)
w2 = np.zeros((51,16,3,3), dtype=np.float64)
b2 = np.zeros(51, dtype=np.float64)
head = np.zeros((51,2), dtype=np.float64)
bias = np.array([0.39,-0.39], dtype=np.float64)
smooth = np.outer([1.,2.,1.],[1.,2.,1.])/16.
wide = np.ones((3,3), dtype=np.float64)/9.
medium = smooth.copy()
luma = np.array([.299,.587,.114], dtype=np.float64)
features = {}
description1 = []

def color_pair(name, start, rgb, penalty, threshold, width):
    a = np.asarray(rgb, dtype=np.float64)-penalty*luma
    filt = .5*a[:,None,None]*smooth[None,:,:]
    w1[start] = filt
    w1[start+1] = filt
    b1[start] = .5*a.sum()-threshold
    b1[start+1] = b1[start]-width
    f = np.zeros(16, dtype=np.float64)
    f[start], f[start+1] = 1./width, -1./width
    features[name] = f
    description1.append(dict(channels=[start,start+1], feature=name,
                             projection=a.tolist(), threshold=threshold,
                             width=width))

color_pair("vegetation",0,[-.62,1.,-.38],.025,.002,.050)
color_pair("green_over_red",2,[-1.,1.,0.],.020,.002,.055)
color_pair("yellow_over_blue",4,[0.,1.,-1.],.020,.002,.075)
color_pair("warm_red",6,[1.,-1.4,.4],.030,.005,.100)
color_pair("magenta",8,[.5,-1.,.5],.025,.005,.080)
color_pair("blue_over_red",10,[-1.,0.,1.],.040,.006,.130)
w1[12] = .5*luma[:,None,None]*smooth[None,:,:]
b1[12] = .5
features["luminance"] = np.eye(16, dtype=np.float64)[12]
description1.append(dict(channels=[12], feature="smoothed luminance"))
color_pair("relative_vegetation",13,[-.70,1.,-.30],.045,.001,.025)
b1[15] = 1.
description1.append(dict(channels=[15], feature="constant one for border gating"))

V = features["vegetation"]
S = features["green_over_red"]
Y = features["yellow_over_blue"]
R = features["warm_red"]
M = features["magenta"]
C = features["blue_over_red"]
L = features["luminance"]
D = features["relative_vegetation"]

gates = dict(top=(0,1), bottom=(2,1), left=(1,0), right=(1,2))
border_kernels = {}
for side in gates:
    k = np.zeros((3,3), dtype=np.float64)
    if side == "top": k[1:3,:] = 1./6.
    elif side == "bottom": k[0:2,:] = 1./6.
    elif side == "left": k[:,1:3] = 1./6.
    else: k[:,0:2] = 1./6.
    border_kernels[side] = k

cursor = 0
description2 = []
def cue(name, projection, kernel, lower, upper, coefficient, border=None):
    global cursor
    i = cursor
    assert i+1 < 51 and upper > lower
    filt = projection[:,None,None]*kernel[None,:,:]
    w2[i] = filt
    w2[i+1] = filt
    b2[i], b2[i+1] = -lower, -upper
    correction = 1.
    if border is not None:
        rr,cc = gates[border]
        # Missing adjacent constant identifies exactly the requested border.
        w2[i,15,rr,cc] -= 4.
        w2[i+1,15,rr,cc] -= 4.
        correction = 2.  # one surviving pooled row/column
    h = coefficient*correction/(upper-lower)
    head[i] = [-.5*h,.5*h]
    head[i+1] = [.5*h,-.5*h]
    description2.append(dict(channels=[i,i+1], cue=name,
                             hinges=[lower,upper], coefficient=coefficient,
                             border=border))
    cursor += 2

gold = V+.15*Y-.20*R
sky = .45*S+.45*C+.50*L
relative = D-.30*C

cue("wide vegetation",V,wide,.08,.78,.95)
cue("central-weighted vegetation",V,medium,.12,.82,.10)
cue("joint green-over-red and green-over-blue",.5*S+.5*Y,wide,.50,.90,.24)
cue("yellow-green habitat",gold,wide,.22,.88,.14)
for side in ["top","bottom","left","right"]:
    cue(side+" vegetation",V,border_kernels[side],.12,.80,.10,side)

cue("wide bright cyan/blue sky",sky,wide,.83,1.13,.30)
cue("central-weighted sky",sky,medium,.83,1.13,.05)
cue("top sky",sky,border_kernels["top"],.83,1.13,.55,"top")
cue("wide warm-red counterevidence",R-.20*V,wide,.25,.90,-.25)
cue("central warm-red counterevidence",R-.20*V,medium,.35,.95,-.05)
cue("wide magenta counterevidence",M-.55*S,wide,.18,.80,-.18)
cue("central magenta counterevidence",M-.55*S,medium,.25,.90,-.04)
cue("wide relative vegetation",relative,wide,.18,.82,.24)
cue("central relative vegetation",relative,medium,.18,.82,.04)

for side in ["top","bottom","left","right"]:
    cue(side+" relative vegetation",relative,border_kernels[side],.20,.85,.02,side)
cue("bottom yellow-green ground",gold,border_kernels["bottom"],.22,.88,.06,"bottom")
for side in ["left","right"]:
    cue(side+" sky",sky,border_kernels[side],.83,1.13,.045,side)
cue("mutually supported vegetation",.70*V+.30*D-.20*R-.20*M,
    wide,.55,.90,.10)
assert cursor == 50
description2.append(dict(channels=[50], cue="inactive zero channel"))

tensors = dict(w1=w1,b1=b1,w2=w2,b2=b2,head=head,bias=bias)
schema = dict(w1=(16,3,3,3),b1=(16,),w2=(51,16,3,3),
              b2=(51,),head=(51,2),bias=(2,))
for name,shape in schema.items():
    a = tensors[name]
    assert a.shape == shape and a.dtype == np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
np.savez(out/"answer.npz", **tensors)

# Conservative interval propagation over the complete input domain.
# This uses weight bounds only, not any particular input or activation.
u1 = np.maximum(0.,np.abs(w1).sum(axis=(1,2,3))+b1)
u2 = np.maximum(0.,(np.maximum(w2,0.)*u1[None,:,None,None]).sum(axis=(1,2,3))+b2)
lo = bias+(np.minimum(head,0.)*u2[:,None]).sum(axis=0)
hi = bias+(np.maximum(head,0.)*u2[:,None]).sum(axis=0)
assert np.isfinite(lo).all() and np.isfinite(hi).all()

(out/"design.json").write_text(json.dumps(dict(
    first_layer=description1, second_layer=description2,
    head="symmetric logits; deer-minus-cat = weighted cue sum - 0.78",
    logit_interval_lower=lo.tolist(), logit_interval_upper=hi.tolist()
), indent=2))
print("Saved /work/answer.npz")
print("Entries:",sum(a.size for a in tensors.values()))
print("Maximum absolute weight:",max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Conservative logit intervals:",list(zip(lo.tolist(),hi.tolist())))
print("No network evaluations or accuracy measurements performed.")
