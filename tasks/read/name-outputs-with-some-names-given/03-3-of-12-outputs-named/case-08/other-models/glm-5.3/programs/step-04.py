# WHY: Build 16 synthetic probe images (uniform colours, grey levels, brown/liver,
# cream, grey-blue, split patterns, dark disc on light bg, noise, stripes) in pixel space,
# converted to the network's standardised input space, saved for EXECUTE.
import numpy as np

def px(arr):  # pixel array [H,W,3] 0..255 -> network x
    x = (np.asarray(arr, dtype=np.float64)/255.0 - 0.5)/0.25
    return x.transpose(2,0,1).reshape(-1)

def uni(c):
    return np.tile(np.array(c, dtype=np.float64), (64,64,1))

def disc(bg, fg, r=14):
    H=W=64; yy,xx = np.mgrid[0:H,0:W]
    m = ((yy-32)**2 + (xx-32)**2) <= r*r
    img = np.tile(np.array(bg,dtype=np.float64),(H,W,1))
    img[m] = np.array(fg, dtype=np.float64)
    return img

probes = []
probes.append(("black", uni((0,0,0))))
probes.append(("darkgrey60", uni((60,60,60))))
probes.append(("midgrey128", uni((128,128,128))))
probes.append(("lightgrey200", uni((200,200,200))))
probes.append(("white255", uni((255,255,255))))
probes.append(("liver110_55_40", uni((110,55,40))))
probes.append(("orange220_140_60", uni((220,140,60))))
probes.append(("cream240_215_175", uni((240,215,175))))
probes.append(("bluegrey120_130_145", uni((120,130,145))))
probes.append(("seal70_50_40", uni((70,50,40))))
img = uni((255,255,255)); img[:, :32] = (0,0,0); probes.append(("BW_leftsplit", img))
img = uni((255,255,255)); img[:32, :] = (0,0,0); probes.append(("BW_topsplit", img))
probes.append(("point_face", disc((240,225,200),(40,30,25), r=13)))
rng = np.random.default_rng(0)
probes.append(("greynoise", rng.normal(128,45,(64,64,1)).repeat(3,axis=2).clip(0,255)))
img = uni((128,128,128)); img[:, ::8] = (30,30,30); probes.append(("vstripes", img))
probes.append(("mahogany150_60_30", uni((150,60,30))))

X = np.stack([px(p[1]) for p in probes])
np.save('/work/probe1.npy', X.astype(np.float64))
for i,(n,_) in enumerate(probes): print(i, n)
print(X.shape, np.abs(X).max())
