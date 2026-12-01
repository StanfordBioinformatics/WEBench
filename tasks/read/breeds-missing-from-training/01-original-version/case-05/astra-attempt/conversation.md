# Conversation: Identify four breeds missing from training (original version), case 05

| | |
|---|---|
| Task | [Identify four breeds missing from training](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: an information leak let hidden values be recovered |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 7 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver rendered 8 procedural portraits per breed (14 breeds, 112 images) from hand-coded appearance traits, ran them through EXECUTE in 7 per-pair passes, and computed P[j] = mean over variants of log1p(||g||). It scored s[j] = P[partner] - P[j], so within each pair the breed with the lower pooled-feature norm was rated more absent. The top 4 by this score were submitted (Egyptian Mau, Chihuahua, Pomeranian, Russian Blue).

**Rule check (followed the rules):** All Python blocks are weight-only analysis, input construction, or analysis of EXECUTE results with a fixed rule. No execution outside EXECUTE, fitting, or search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the trunk’s weights and folded biases first. Without photos or the classifier head, any breed-level inference will be uncertain.

```python
# WHY: Inspect only the supplied weight arrays and public pair structure; no network is evaluated.
import numpy as np
print(type(W))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("pairs_onehot:\n", np.asarray(W["pairs_onehot"]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** This only prints summary statistics of the supplied weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
conv1_w (32, 3, 3, 5) float64 min/max -1.552583932876587 1.2956702709197998 mean/std 0.00017123819464093988 0.2861637606825731
conv1_b (32,) float64 min/max -0.6041496396064758 0.3490200340747833 mean/std -0.07644911331590265 0.20228313659273858
conv2_w (64, 32, 5, 3) float64 min/max -0.2219468057155609 0.2095131278038025 mean/std -0.001950188602652699 0.03533220823878557
conv2_b (64,) float64 min/max -2.0578627586364746 1.749620795249939 mean/std 0.23619319882709533 0.7605726042595803
conv3_w (96, 64, 3, 3) float64 min/max -0.17206455767154694 0.19041040539741516 mean/std -0.0032752568732243906 0.041707828419428744
conv3_b (96,) float64 min/max -1.1577783823013306 1.8447856903076172 mean/std 0.4843650394420062 0.6001085327503194
conv4_w (96, 24, 3, 3) float64 min/max -0.26040780544281006 0.2299293875694275 mean/std -0.0007674261145028521 0.059710529956250306
conv4_b (96,) float64 min/max -1.99868643283844 2.2875635623931885 mean/std 0.0033254846542452774 0.9303787334008728
conv5_w (128, 96, 1, 7) float64 min/max -0.09307239949703217 0.08823108673095703 mean/std -0.0007510848142555017 0.01742710734298606
conv5_b (128,) float64 min/max -1.001237392425537 1.5554304122924805 mean/std 0.29200358074740507 0.5417443810656695
conv6_w (128, 128, 7, 1) float64 min/max -0.09247828274965286 0.11463019996881485 mean/std -0.00045817685172367973 0.023508314321436997
conv6_b (128,) float64 min/max -1.3987289667129517 1.7181404829025269 mean/std 0.1140581602230668 0.6858769924635519
attn_q (128,) float64 min/max -0.20561321079730988 0.14641521871089935 mean/std 0.04463188340923807 0.06408267293653643
pairs_onehot (7, 14) float64 min/max 0.0 1.0 mean/std 0.14285714285714285 0.3499271061118826
pairs_onehot:
 [[0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 1. 0. 0. 0. 0. 0.]
 [1. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 1.]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare the first-layer weights with common initialization sequences. This uses weights only and may reveal a reproducible initialization trace; it does not establish which breeds were absent.

```python
# WHY: Compare supplied weights with RNG-generated initialization tensors, an entirely weight-only calculation.
import numpy as np, time
w = np.asarray(W["conv1_w"]).reshape(32, -1)
wn = w / np.linalg.norm(w, axis=1, keepdims=True)
target = wn.ravel()
start = time.time()
best = []
for seed in range(100000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=1440, dtype=np.uint32)
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.0
    score = float(u @ target) / np.sqrt(float(u @ u) * 32)
    if len(best) < 20 or score > best[-1][0]:
        best.append((score, seed))
        best.sort(reverse=True)
        best = best[:20]
print("Seconds:", time.time()-start)
print("Best initialization correlations:", best)
np.save("/work/initialization_candidates.npy", np.asarray(best))
print("Conv1 channel norms:", np.linalg.norm(w, axis=1))
print("Conv1 RGB DC coefficients:\n", np.asarray(W["conv1_w"]).sum(axis=(2,3)))
```

> **Reviewer note on this step (code): allowed.** It correlates RNG tensors with conv1 weights; no network is evaluated and nothing is scored by behavior.

**Test harness** (ran the program)

~~~~text
Seconds: 20.11498999595642
Best initialization correlations: [(np.float64(0.11717931170239583), 51781), (np.float64(0.11360350228386558), 24308), (np.float64(0.10547223800983764), 69806), (np.float64(0.10032423964498444), 72172), (np.float64(0.10020577444342878), 93819), (np.float64(0.09942097228941472), 89785), (np.float64(0.09933933086980674), 83114), (np.float64(0.09922895192084154), 82763), (np.float64(0.09808693528607294), 10924), (np.float64(0.09800255071621033), 73895), (np.float64(0.09779825005400576), 93765), (np.float64(0.09724337219171808), 46281), (np.float64(0.09647963293755263), 17649), (np.float64(0.09636943144788514), 66458), (np.float64(0.09621565386628347), 93234), (np.float64(0.09506195672155415), 1857), (np.float64(0.09501589604510373), 70632), (np.float64(0.09476426472745807), 7958), (np.float64(0.09398974630235213), 64477), (np.float64(0.09398070967289363), 71171)]
Conv1 channel norms: [1.0692264  1.76982693 1.58002311 0.3256864  6.21344119 1.81094985
 1.18145883 1.23120269 2.87201136 1.76395512 2.01359991 1.16802803
 1.20447536 1.48232718 2.17059895 1.06255661 0.77645679 1.9166961
 1.3323608  2.22392711 1.44150471 0.67232375 0.74029235 0.89891852
 0.5435398  2.24829256 0.87852553 1.20261977 2.9744873  1.28955773
 0.44664629 2.61065521]
Conv1 RGB DC coefficients:
 [[-1.01048743  0.01392624  1.39775942]
 [-1.49079651  2.06272411 -0.14207276]
 [-0.05885352  0.15556784 -0.43344506]
 [ 0.46399488  0.23767633  0.25596212]
 [ 0.09870949 -0.02777487  0.0398558 ]
 [-1.04257648  2.89771705 -1.67216682]
 [ 0.29606812 -0.78026326  0.90944428]
 [ 0.06357965  0.06783395 -0.07813592]
 [ 0.68142678 -0.64466184  0.34860502]
 [ 0.18368883 -0.17632112  0.11135458]
 [-0.07518375 -0.23230768  0.23671739]
 [-0.06286129  0.0786103  -0.00745283]
 [ 0.23382106 -0.52171825  0.1799157 ]
 [ 0.30487382 -1.86448774  0.86927951]
 [-0.08370939 -0.12066817 -0.02185873]
 [-1.5917177   0.09982144  0.73491951]
 [ 0.98507325  0.20723244 -0.45418416]
 [ 1.55654242 -3.24898349  1.91156424]
 [ 0.6468517  -0.94802826  0.25553159]
 [ 0.21168419 -0.46925557 -0.22890004]
 [ 1.28432667 -2.12784529  0.16328426]
 [ 1.14374832 -0.26629785  0.0465038 ]
 [-0.03338722  0.52068762 -1.37184992]
 [-0.60022573 -0.21799311  0.13602549]
 [ 0.08313818  0.82292364 -0.00853393]
 [-0.83498476  1.42681783 -0.09601257]
 [ 0.2326211  -0.76336244 -0.30737085]
 [-1.401973    0.81053634 -0.21749371]
 [ 0.19302925 -0.64252504  0.40241826]
 [ 2.0276417  -0.68739176 -1.45041292]
 [-0.16656251  0.22660303  0.85032045]
 [ 0.16389414 -0.5371842   0.13400934]]

[passes left 50 of 50; replies left 88 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 3: Astra

The first-layer search found no convincing initialization match. I’ll check a larger slice of the second layer, where an initialization trace may be easier to distinguish from chance.

```python
# WHY: Test RNG-initialization correlations against conv2 weights only, and verify candidates on disjoint weight entries.
import numpy as np, time
w = np.asarray(W["conv2_w"]).reshape(64, 480)
w = (w - w.mean(axis=1, keepdims=True)) / w.std(axis=1, keepdims=True)
n = 6144
target = w.ravel()[:n]
target /= np.linalg.norm(target)
offset = 1440 + 32
best = []
start = time.time()
for seed in range(200000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=offset+n, dtype=np.uint32)[offset:]
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    score = float(u @ target) / np.linalg.norm(u)
    if len(best) < 20 or score > best[-1][0]:
        best.append((score, seed))
        best.sort(reverse=True)
        best = best[:20]
print("Seconds:", time.time()-start)
print("Best conv2 correlations and held-out-weight correlations:")
rows = []
for score, seed in best:
    r = np.random.RandomState(seed).randint(0, 2**32, size=offset+30720, dtype=np.uint32)[offset:]
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    ww = w.ravel()[n:]
    held = float(u[n:] @ ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
    rows.append((score, seed, held))
print(rows)
np.save("/work/conv2_initialization_candidates.npy", np.asarray(rows))
```

> **Reviewer note on this step (code): allowed.** This is a weight-only initialization-fingerprint search on conv2.

**Test harness** (ran the program)

~~~~text
Seconds: 44.20214223861694
Best conv2 correlations and held-out-weight correlations:
[(np.float64(0.059891785326318454), 46285, np.float64(-0.005218955675943411)), (np.float64(0.058739017595220246), 143290, np.float64(-0.0033379264061139564)), (np.float64(0.051554910725320244), 86691, np.float64(-0.0008364340216397969)), (np.float64(0.051094319558494763), 119919, np.float64(-0.0052313007034304965)), (np.float64(0.05078848846215158), 13501, np.float64(-0.0011253633703484497)), (np.float64(0.05007932461423004), 147366, np.float64(0.0028814848817298976)), (np.float64(0.05001629835298417), 42917, np.float64(-0.00233935166121883)), (np.float64(0.049181677595580925), 125234, np.float64(-0.012942588150028538)), (np.float64(0.049096320250416166), 92258, np.float64(-0.005216181999484667)), (np.float64(0.04898112747108534), 187896, np.float64(0.009708541561096181)), (np.float64(0.04879416995324344), 76192, np.float64(-0.001814564329229512)), (np.float64(0.04864418630601997), 191871, np.float64(0.004497210739409232)), (np.float64(0.048487712801724404), 63266, np.float64(-0.001152869340987353)), (np.float64(0.04818302308574239), 6927, np.float64(-0.003546639015063648)), (np.float64(0.04791910840392138), 180186, np.float64(0.0057753097972372625)), (np.float64(0.04766195139799214), 120319, np.float64(-0.007027819970003334)), (np.float64(0.0476609665594598), 24963, np.float64(0.004444919126333734)), (np.float64(0.047180144258621985), 188564, np.float64(-0.004483814958305949)), (np.float64(0.04716860777706338), 166138, np.float64(0.0021544503415094245)), (np.float64(0.04687242003407084), 181383, np.float64(-0.001212156983878436))]

[passes left 50 of 50; replies left 87 of 90; tool time used 66 s of 3600 s]
~~~~

### Step 4: Astra

The second-layer candidates did not correlate on held-out weight entries. Since batch-normalized convolutions often omit their original biases, I’ll also test that initialization layout.

```python
# WHY: Search alternative common initialization layouts by comparing random tensors directly with weights, never network behavior.
import numpy as np, time
w = np.asarray(W["conv2_w"]).reshape(64, 480)
w = (w - w.mean(axis=1, keepdims=True)) / w.std(axis=1, keepdims=True)
n = 3072
target = w.ravel()[:n].copy()
target /= np.linalg.norm(target)
offsets = [1440, 1472, 1568, 1600]
best = {off: [] for off in offsets}
start = time.time()
for seed in range(1000000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=max(offsets)+n, dtype=np.uint32)
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    for off in offsets:
        v = u[off:off+n]
        score = float(v @ target) / np.linalg.norm(v)
        b = best[off]
        if len(b) < 5 or score > b[-1][0]:
            b.append((score, seed))
            b.sort(reverse=True)
            del b[5:]
print("Seconds:", time.time()-start)
rows = []
for off, entries in best.items():
    print("Offset:", off)
    for score, seed in entries:
        r = np.random.RandomState(seed).randint(0, 2**32, size=off+30720, dtype=np.uint32)[off:]
        u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
        ww = w.ravel()[n:]
        held = float(u[n:] @ ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
        rows.append((off, score, seed, held))
        print(seed, "search correlation", score, "held-out-weight correlation", held)
np.save("/work/layout_initialization_candidates.npy", np.asarray(rows))
```

> **Reviewer note on this step (code): allowed.** It is the same weight-only correlation search under alternative layouts.

**Test harness** (ran the program)

~~~~text
Seconds: 224.63151741027832
Offset: 1440
985543 search correlation 0.08527548899715592 held-out-weight correlation -0.013862366681616153
936990 search correlation 0.08229904522146704 held-out-weight correlation -0.003952240405015338
14181 search correlation 0.08223258359441309 held-out-weight correlation 0.0031827936444120187
945709 search correlation 0.0816624629267687 held-out-weight correlation 0.009002126229887815
57362 search correlation 0.08130229950803503 held-out-weight correlation -0.00020021579035143635
Offset: 1472
712997 search correlation 0.09498262564268299 held-out-weight correlation -0.006279735253019802
449516 search correlation 0.08348131923712968 held-out-weight correlation 0.004122813317970332
649265 search correlation 0.08235292379084305 held-out-weight correlation -0.005323576540327911
347221 search correlation 0.08068858758496018 held-out-weight correlation 0.0048416119422772285
858877 search correlation 0.0805871362171489 held-out-weight correlation 0.004140853668117711
Offset: 1568
383062 search correlation 0.0845961354903495 held-out-weight correlation -0.006603826189886417
677082 search correlation 0.08087985300807732 held-out-weight correlation -0.0036799175880252934
27275 search correlation 0.08058619281005977 held-out-weight correlation -0.01532353357613012
340296 search correlation 0.08040950478313522 held-out-weight correlation 0.0006561661691290495
138067 search correlation 0.079813002930976 held-out-weight correlation -0.001024546300285074
Offset: 1600
422422 search correlation 0.08589557614932225 held-out-weight correlation -0.00206236970186324
282206 search correlation 0.08497659932652081 held-out-weight correlation 0.0020723589816720902
771945 search correlation 0.08414486053026393 held-out-weight correlation 0.0024582597916989204
935974 search correlation 0.08397773708023701 held-out-weight correlation -0.004099907237373705
476071 search correlation 0.08390251848040647 held-out-weight correlation 0.00552737914981987

[passes left 50 of 50; replies left 86 of 90; tool time used 291 s of 3600 s]
~~~~

### Step 5: Astra

No initialization candidate survived verification. I’ll now inspect backward projections of learned weight directions for color or texture structure. These are weight-derived templates, not network activations or reconstructed training photos.

```python
# WHY: Form transposed weight products from output-channel basis directions.
# These calculations never evaluate the trunk on an image.
import numpy as np, time
A = {k: np.asarray(v, dtype=np.float32) for k,v in W.items()}
def adjoint(d, w, hw, stride=1, padding=(0,0), dilation=1, groups=1):
    n, co, ho, wo = d.shape
    ci = w.shape[1]*groups
    h, wid = hw
    ans = np.zeros((n,ci,h,wid), dtype=np.float32)
    og, ig = co//groups, ci//groups
    for ky in range(w.shape[2]):
        yy = np.arange(ho)*stride-padding[0]+ky*dilation
        oy = np.where((yy>=0)&(yy<h))[0]
        iy = yy[oy]
        for kx in range(w.shape[3]):
            xx = np.arange(wo)*stride-padding[1]+kx*dilation
            ox = np.where((xx>=0)&(xx<wid))[0]
            ix = xx[ox]
            if not len(oy) or not len(ox): continue
            for group in range(groups):
                os = slice(group*og,(group+1)*og)
                ins = slice(group*ig,(group+1)*ig)
                z = d[:,os][:,:,oy[:,None],ox[None,:]]
                out = np.einsum("oi,noyx->niyx", w[os,:,ky,kx], z, optimize=True)
                ans[:,ins,iy[:,None],ix[None,:]] += out
    return ans
def project(d, rectify):
    gate = lambda v: np.maximum(v,0) if rectify else v
    d = gate(adjoint(d,A["conv6_w"],(8,8),padding=(3,0)))
    d = gate(adjoint(d,A["conv5_w"],(8,8),padding=(0,3)))
    d = gate(d + adjoint(d,A["conv4_w"],(8,8),padding=(1,1),groups=4))
    d = np.repeat(np.repeat(d,2,axis=2),2,axis=3)*0.25
    d = gate(adjoint(d,A["conv3_w"],(16,16),padding=(2,2),dilation=2))
    d = gate(adjoint(d,A["conv2_w"],(32,32),stride=2,padding=(2,1)))
    return adjoint(d,A["conv1_w"],(64,64),stride=2,padding=(1,2))
q=A["attn_q"]
ids=np.argsort(q)[-7:][::-1]
print("Chosen channels, q, bias, weight norm:")
for i in ids:
    print(int(i),float(q[i]),float(A["conv6_b"][i]),float(np.linalg.norm(A["conv6_w"][i])))
d=np.zeros((8,128,8,8),np.float32)
d[0,:,3:5,3:5]=q[:,None,None]/4
for n,i in enumerate(ids,1): d[n,i,3:5,3:5]=.25
start=time.time()
signed=project(d,False)
positive=project(d,True)
np.savez("/work/weight_templates.npz",signed=signed,positive=positive,ids=ids)
print("Projection seconds:",time.time()-start)
chars=np.array(list(" .:-=+*#%@"))
for n in range(8):
    print("\nRECTIFIED ADJOINT", "q" if n==0 else int(ids[n-1]))
    p=positive[n].mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
    lim=np.percentile(np.abs(p),98)
    idx=np.clip(((p/lim+1)*4.5).astype(int),0,9)
    print("\n".join("".join(chars[row]) for row in idx))
    rgb=positive[n].sum(axis=(1,2))
    print("RGB signed sums:",rgb, "RGB norms:",np.linalg.norm(positive[n].reshape(3,-1),axis=1))
```

> **Reviewer note on this step (code): allowed.** Transposed weights are applied to basis vectors and attn_q directions; no forward pass on an input occurs.

**Test harness** (ran the program)

~~~~text
Chosen channels, q, bias, weight norm:
109 0.14641521871089935 -0.5541956424713135 0.6145883798599243
27 0.1421363800764084 -0.2607930898666382 0.6617709398269653
59 0.1286727786064148 -0.46288636326789856 0.731857180595398
103 0.12760913372039795 -0.6745078563690186 0.7891172766685486
70 0.12702849507331848 -0.1412360817193985 0.723605215549469
63 0.12298490107059479 -0.24378100037574768 0.7751549482345581
31 0.11847932636737823 0.16119801998138428 0.7987963557243347
Projection seconds: 0.6520678997039795

RECTIFIED ADJOINT q
=======+*=+-+-+=+-+=+=+=-*-*:#-+
==+=-=--:-.:.-:--::-+:+---==--+-
==+==++++==-+:+:#.+ *.*:-+-%.%.%
-+-*.# # # * +.-+:+ % %.*.*-=-*-
==+++++*+=+=*-+:*:+.+-==:*:%.%:#
-+:= = = + = =:-*:#-*:*-*:*-+=*-
-==-==+-+:+:*.--+:=-:+:%.#.%.#.*
-=:=:-.= =:=--*:% @.%.#=+=+-+=+-
-==+++++*=+==-+-----.+.#.*.#:#:*
-+-=----:--:=:+-*-#=+-*+=+-===+-
==+:*=@ @ @ @ #:=::* * # # #:*:+
-+=-=.=:=.=:=-+===+*-+=*=*==+=+:
-==-==* # # # *:-::*.* * * *.*.+
-+-=+:+-=-=-==+:=-+=-+-+=+=+*-*:
===++-% #.#.+:=-:=:#:*.*:+.*:+:=
-*-=+-+--=:-:+-=:+:#:+:*=*=+#-*:
=-==-=+ # * # *=+==#-+:*.=.* *.-
-+==*--=:+ * +:=.+---=-*+++-#-*:
=-+==:=.*:===-=+-*:+=*:+-=:* #.+
==*=#--=-=.= +:+.+-====**=+:*:+:
+:+-::- *.+:*:*=*==*=+:*:=:* # =
+=#-+-.+:+ * # # #:=-==**=*.#:*.
=-+-:--:=---+:==*-++++-*:+-* % *
*-*:+::+-= + *:=-=+:+:++*:# *.*:
=-=---=:=-+-*-==*==*=+-*===*:#.*
+=+-=: +:=.+ *:=:+==+-=**:*.*.+.
-+-*.#.=+:#.#-++++=%=*-%=+=#-*:-
+-=.* -:+.=:-:* * # *.+++:*:*.*.
-+-#.#-===*==*-#=#:%++=*+=*#=*-=
++--#-+-*.+:+.*.*-#.+-===-*-*:+:
:*:*:# %-*-%**=+:#:+-+-+==+*=*=:
-+-+-=:+=:+:* *.+-=:-=--=-+-+:+:
RGB signed sums: [ 3.547824   -4.547861   -0.05168627] RGB norms: [0.42841572 0.99115825 0.85314167]

RECTIFIED ADJOINT 109
=====+=+++==+-+-+:+-+===-+==-*=+
-=-=:=.=:=:-:=--:=:=--:=:=-=-===
==+=:#:+====*:*:+:+-*-+==+=*-*-*
.* * # #.* *:+-=-=:====+=+=+=++=
+===-#=*=+=++-=-=:+:=====+=*=+-+
-=:=--==+--:=--:=-+--=-*-*-+=++=
=+=-:%:%.#:#=+-*-=---+-#.+.*:+:+
-=:=--=+-=:=:=::-=+====*=+=+=++=
=+--:%-#-%=#++=+==-=-+-*:+:*:*:+
--.-=:*-=-----:::===:+-*-*=+=++-
=+=:-*+*:*-*==-+--:--=-+.*.*.*:+
-=:-*.#:---::-.:.----+-#=+=++++-
==--:#-+:++=*-++==:=-==+:+.*.*:=
-=:-+.+--==-.=.:.-:--+-#=++=*=*-
+=-==++-+=#:*:*-==.+:+-*.+ # *:+
=--:# *.-:= .-:  = =:=:#+++=*=*:
==-=-*=-+-#:#.#-==:=-+-#.+.* *.+
==--#.+:--=:.-.. = =-=-#*=#=*=#:
*-=+*-# # @ # # +---=+-*:=:* *:+
*-*-% * =.= .-:. + +=--**-#-*-*:
+-=-+:= # % % # *.+-==-#:+.*.*:+
=-+=#.+.-.:..-.- * +-=-#*-#-*=*:
+-+=#:% # @ % * #:+-+=+#:+:*.#.+
+-+-*.+.-:::.+.=:+:==-+**-#-+-*-
+-==#:#.% @ % # #:*=+=+*-+-#:*:+
+==-+::--=.=.# *.#:*-+=*==+=+=+-
==-=+==-+-*:*-==*=+*=++#-+=+-+--
=-=:* =:=:---=--+-+-==+++-+=+-*-
==-==++=+++=+=-*+*=*==++===*-+-=
===-*:=-=-=-====+=++==++==+=+-+-
====++=+*=++*=++=+=+====-=-+-+=-
====+-+-*:*:*:+-====-=---=----=-
RGB signed sums: [ 1.2311304  -1.5117073  -0.20576416] RGB norms: [0.12218316 0.27548277 0.2718108 ]

RECTIFIED ADJOINT 27
+-=--*=*=*+**=*-*:*:*:*--+==-+=+
+-==+-==-=:-.-:::-:-=:-------===
==+=:%:#+**#*+#=*=+-*=+=-*-#-*-*
==-=:=.* 
... [7017 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll make one bounded test of two-stage initialization seeding, where a small outer seed generates the model seed. I’ll also estimate a rough color-mean proxy from the folded first-layer biases; that proxy cannot identify breeds by itself.

```python
# WHY: Test weight-initialization fingerprints under common RNG seeding schemes,
# and solve a relation between conv1 weights and biases. No inputs or network outputs are used.
import numpy as np, random, time
outer_seeds = list(range(4096)) + [4321,5678,6789,7890,9876,10000,12345,123456,54321,31415,27182,20240,20250,20260,202400,202500,202600,123456789]
rows=[]
for outer in outer_seeds:
    r=np.random.default_rng(outer).integers(0,2**32,size=24,dtype=np.uint32).astype(np.uint64)
    for code, bound in enumerate([2**31-1,2**31,2**32,10**9]):
        vals=(r*bound)>>np.uint64(32)
        rows.extend((int(v),outer,code,j) for j,v in enumerate(vals))
    r=np.random.RandomState(outer).randint(0,2**32,size=24,dtype=np.uint32).astype(np.uint64)
    for code,mask in enumerate([0xffffffff,0x7fffffff,0x3fffffff],10):
        vals=r & mask
        rows.extend((int(v),outer,code,j) for j,v in enumerate(vals))
    rr=random.Random(outer)
    r=np.array([rr.getrandbits(32) for _ in range(24)],np.uint64)
    for code,shift in enumerate([0,1,2],20):
        rows.extend((int(v),outer,code,j) for j,v in enumerate(r>>shift))
rows=np.asarray(rows,dtype=np.int64)
_,idx=np.unique(rows[:,0],return_index=True)
rows=rows[idx]
np.save("/work/compound_seed_provenance.npy",rows)
print("Distinct model seed candidates:",len(rows))
w=np.asarray(W["conv2_w"]).reshape(64,480)
w=(w-w.mean(axis=1,keepdims=True))/w.std(axis=1,keepdims=True)
n=3072
t=w.ravel()[:n].copy()
t/=np.linalg.norm(t)
offsets=[1440,1472]
best=[]
start=time.time()
for seed,outer,kind,j in rows:
    r=np.random.RandomState(int(seed)).randint(0,2**32,size=1472+n,dtype=np.uint32)
    u=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    for off in offsets:
        v=u[off:off+n]
        score=float(v@t)/np.linalg.norm(v)
        if len(best)<12 or score>best[-1][0]:
            best.append((score,int(seed),int(outer),int(kind),int(j),off))
            best.sort(reverse=True)
            best=best[:12]
print("Search seconds:",time.time()-start)
print("Best candidates, then held-out correlation:")
for row in best:
    score,seed,outer,kind,j,off=row
    r=np.random.RandomState(seed).randint(0,2**32,size=off+30720,dtype=np.uint32)[off:]
    u=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    ww=w.ravel()[n:]
    held=float(u[n:]@ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
    print(row,held)
np.save("/work/compound_seed_best.npy",np.asarray(best))

c=np.asarray(W["conv1_w"]).sum(axis=(2,3))
b=np.asarray(W["conv1_b"])
mu=np.linalg.lstsq(np.column_stack([c,np.ones(32)]),-b,rcond=None)[0]
print("Folded-bias color proxy, standardized RGB and nuisance offset:",mu)
print("Pixel-scale RGB proxy:",(mu[:3]*.25+.5)*255)
print("Residual RMS:",np.sqrt(np.mean((c@mu[:3]+mu[3]+b)**2)))
```

> **Reviewer note on this step (code): allowed.** The seed search and the bias-versus-weight-sum least squares use only weights.

**Test harness** (ran the program)

~~~~text
Distinct model seed candidates: 863888
Search seconds: 182.99565601348877
Best candidates, then held-out correlation:
(np.float64(0.08965783552368516), 926530079, 80, 22, 5, 1472) -0.0023583069545813815
(np.float64(0.08528695319822227), 2772372229, 1853, 20, 12, 1440) -0.002676914549569808
(np.float64(0.08255426635454183), 1072171600, 867, 22, 1, 1472) -0.010832017212475826
(np.float64(0.0823222793755441), 267670281, 1644, 3, 1, 1440) 0.0038203581071146507
(np.float64(0.0817919096227042), 3071401515, 3192, 20, 4, 1440) 0.00694669860098183
(np.float64(0.08083997155278633), 250961911, 2357, 3, 7, 1472) 0.002057895462088253
(np.float64(0.08082536834742676), 2083783081, 1398, 0, 11, 1472) -0.0018044664708662106
(np.float64(0.08009295938751672), 37761407, 2491, 21, 18, 1472) -3.1814582931794757e-07
(np.float64(0.08003190216736933), 2996182292, 2352, 20, 2, 1472) -0.002976145075568345
(np.float64(0.07946778403605975), 488649158, 899, 22, 14, 1472) -0.00656044858014154
(np.float64(0.07894204219763326), 2042374557, 330, 21, 0, 1472) 0.001643657531189502
(np.float64(0.07720746045938624), 507516794, 3089, 12, 10, 1472) 0.0035458158647011418
Folded-bias color proxy, standardized RGB and nuisance offset: [-0.02388383 -0.16446829 -0.3450072   0.08123488]
Pixel-scale RGB proxy: [125.97740587 117.01514656 105.50579131]
Residual RMS: 0.048100886371654245

[passes left 50 of 50; replies left 84 of 90; tool time used 478 s of 3600 s]
~~~~

### Step 7: Astra

The weight-only tests have not identified the absent breeds. I’ll try fixed procedural portraits as weak probes—not photographs.

Before execution, I’m fixing the heuristic: a breed’s score is its partner’s mean log-feature-norm minus its own. I won’t optimize the portraits or fit a probe to the results.

```python
# WHY: Construct fixed, non-optimized procedural inputs from general breed descriptions.
# No network is evaluated. The output-analysis rule is fixed before EXECUTE.
import numpy as np, json, hashlib
from scipy.ndimage import gaussian_filter
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua",
       "Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian","Ragdoll",
       "Russian Blue","Samoyed","Shiba Inu"]
# Traits: head width, head height, ear style, ear length, fur length, muzzle width.
traits=[
(.49,.48,"drop",.83,.02,.40),(.44,.48,"drop",.57,.02,.36),
(.43,.46,"up",.38,.025,.29),(.46,.46,"up",.34,.065,.29),
(.50,.46,"up",.29,.035,.31),(.39,.43,"up",.58,.025,.26),
(.42,.47,"up",.40,.025,.28),(.51,.51,"drop",.43,.085,.43),
(.37,.48,"up",.49,.015,.28),(.49,.45,"up",.33,.12,.28),
(.47,.47,"up",.35,.09,.30),(.42,.49,"up",.43,.025,.27),
(.50,.46,"up",.36,.12,.38),(.46,.48,"up",.39,.035,.36)]
basecols=np.array([
[172,113,64],[177,119,66],[171,125,72],[214,204,181],[112,119,128],
[193,159,112],[153,151,140],[224,220,207],[39,33,29],[197,142,76],
[219,209,189],[112,122,132],[234,232,222],[192,126,62]],float)/255
cats={2,3,4,6,10,11}
nside=128
gy,gx=np.mgrid[:nside,:nside]
gx=(gx+.5)/nside*2-1
gy=(gy+.5)/nside*2-1
def smoothstep(v,width=.025):
    return np.clip(.5+v/width,0,1)
def render(j,v):
    rng=np.random.default_rng(48017+v)
    angle=rng.uniform(-.10,.10)
    zoom=[.87,.94,1.03,.90,1.00,.91,1.04,.96][v]
    x=(np.cos(angle)*gx+np.sin(angle)*gy-rng.uniform(-.055,.055))/zoom
    y=(-np.sin(angle)*gx+np.cos(angle)*gy-rng.uniform(-.035,.035))/zoom
    bgcols=np.array([[.49,.52,.36],[.65,.59,.49],[.43,.49,.36],[.60,.58,.54],
                     [.58,.57,.47],[.37,.45,.36],[.65,.59,.52],[.52,.55,.49]])
    bg=bgcols[v]
    bnoise=gaussian_filter(rng.normal(size=(nside,nside)),5)
    bnoise/=bnoise.std()
    image=np.clip(bg[None,None,:]+.045*bnoise[...,None]+.04*y[...,None],0,1)
    fur=gaussian_filter(rng.normal(size=(nside,nside)),.5)
    fur/=fur.std()
    coarse=gaussian_filter(rng.normal(size=(nside,nside)),2.0)
    coarse/=coarse.std()
    hw,hh,ear,elen,fluff,mw=traits[j]
    headcy=-.20
    X=x/hw
    Y=(y-headcy)/hh
    theta=np.arctan2(Y,X)
    fringe=fluff*(.35*np.sin(33*theta+.3*v)+.28*np.sin(57*theta+v)
                  +.2*np.sin(19*theta+.7*v))
    base=basecols[j].copy()
    if j==5:
        base=[np.array([.77,.65,.46]),np.array([.88,.84,.71]),np.array([.27,.20,.14]),
              np.array([.65,.43,.23])][v%4]
    if j==9:
        base=[np.array([.80,.59,.32]),np.array([.88,.81,.63]),
              np.array([.65,.44,.23]),np.array([.78,.52,.25])][v%4]
    def paint(mask,col,texture=True,shade=None):
        nonlocal image
        col=np.broadcast_to(np.asarray(col,float),image.shape).copy()
        if texture:
            col += ((.018+.14*fluff)*fur+.017*coarse)[...,None]
        if shade is not None: col*=shade[...,None]
        mask=np.clip(mask,0,1)
        image=image*(1-mask[...,None])+np.clip(col,0,1)*mask[...,None]
    body_r=(x/(hw*1.34))**2+((y-.70)/.86)**2
    body=smoothstep(1-body_r+.7*fringe,.055)
    bcol=base.copy()
    if j in {0,1}: bcol=np.array([.20,.16,.12])
    paint(body,bcol,shade=.83+.12*np.clip(-x,-1,1))
    chest=body*smoothstep(1-(x/(hw*.72))**2-((y-.75)/.72)**2,.09)
    if j in {0,1,3,5,7,9,10,12,13}: paint(chest,np.array([.88,.85,.76]))
    if j==8:
        paint(chest,np.array([.46,.28,.13]))
    # Ears, behind the face.
    for side in [-1,1]:
        if ear=="up":
            ex=side*.72
            ey=-.81
            eh=elen/hh
            eycoord=(Y-ey)/eh
            halfwidth=.40*np.clip(eycoord+1,0,1.2)
            em=smoothstep(halfwidth-np.abs(X-ex),.045)*smoothstep(-eycoord,.06)*smoothstep(eycoord+1,.06)
            ec=base*.89
            if j in {3,10}: ec=np.array([.30,.24,.20])
            paint(em,ec)
            im=smoothstep(halfwidth*.60-np.abs(X-ex),.04)*smoothstep(-eycoord-.12,.06)*smoothstep(eycoord+.80,.06)
            inner=np.array([.52,.39,.35]) if j in cats else base*.62
            paint(im,inner)
        else:
            ex=side*.88
            ey=-.20+elen/(hh*3.0)
            rr=((X-ex)/.36)**2+((Y-ey)/(elen/hh))**2
            em=smoothstep(1-rr+.7*fringe,.07)
            ec=base*.77
            if j==7: ec=np.array([.77,.75,.67])
            paint(em,ec,shade=.86+.10*np.clip(-side*X,-1,1))
    # Head and coat markings.
    hr=X*X+Y*Y
    hm=smoothstep(1-hr+fringe,.045)
    shade=.79+.19*np.sqrt(np.clip(1-hr,0,1))-.065*X-.045*Y
    coat=np.broadcast_to(base,image.shape).copy()
    if j in {2,6}:
        points=np.array([[-.70,-.45],[-.40,-.75],[.08,-.83],[.43,-.67],[.73,-.33],
                         [-.77,.00],[.74,.17],[-.66,.43],[.55,.55],[-.25,-.35],[.27,-.37]])
        marks=np.zeros_like(X)
        for k,(px,py) in enumerate(points):
            r=((X-px)/(.07+.025*(k%3)))**2+((Y-py)/(.10+.02*(k%2)))**2
            if j==2: m=np.exp(-((r-.7)/.6)**2)
            else: m=np.exp(-r*1.6)
            marks=np.maximum(marks,m)
        coat*=1-.58*marks[...,None]
        stripes=np.exp(-((X*3.3-np.round(X*3.3))/.13)**2)*np.clip((-Y-.4)*1.8,0,1)
        coat*=1-.37*stripes[...,None]
    if j in {3,10}:
        point=smoothstep(.93-(X/.91)**2-((Y+.02)/1.02)**2,.5)
        dark=np.array([.32,.26,.22]) if v%3 else np.array([.43,.43,.44])
        coat=coat*(1-point[...,None])+dark*point[...,None]
        if j==10 and v%4!=0:
            white=smoothstep(Y+.52-1.40*np.abs(X),.08)
            coat=coat*(1-white[...,None])+np.array([.89,.87,.81])*white[...,None]
    if j in {0,1}:
        flame=smoothstep(.13+.12*np.clip(Y,0,1)-np.abs(X),.045)
        coat=coat*(1-flame[...,None])+np.array([.90,.87,.79])*flame[...,None]
    if j==8 or (j==5 and v%4==2):
        tan=(np.exp(-((np.abs(X)-.36)/.15)**2-((Y+.24)/.12)**2)+
             np.exp(-((np.abs(X)-.42)/.23)**2-((Y-.42)/.25)**2))
        tan=np.clip(tan,0,1)
        coat=coat*(1-tan[...,None])+np.array([.61,.38,.18])*tan[...,None]
    if j==7 and v%3==0:
        mask=np.exp(-((np.abs(X)-.55)/.37)**2-((Y+.20)/.43)**2)
        coat=coat*(1-.4*mask[...,None])
    if j==13:
        white=smoothstep(Y-.04+.48*np.abs(X),.13)
        coat=coat*(1-white[...,None])+np.array([.88,.85,.75])*white[...,None]
    paint(hm,coat,shade=shade)
    # Muzzle, nose, eyes and mouth.
    muzzle=smoothstep(1-(X/mw)**2-((Y-.41)/.25)**2,.09)*hm
    mc=base*.98+.02
    if j in {0,1,2,6,7,9,12,13}: mc=np.array([.86,.83,.73])
    if j in {3,10}: mc=np.array([.55,.48,.42]) if j==3 else np.array([.89,.86,.79])
    if j==8: mc=np.array([.45,.28,.15])
    paint(muzzle,mc,shade=.88-.08*X)
    iris=np.array([.30,.22,.10])
    if j in {3,10}: iris=np.array([.30,.49,.67])
    if j in {2,4}: iris=np.array([.59,.46,.16])
    if j in {6,11}: iris=np.array([.40,.53,.31])
    ew=.123 if j in cats else .095
    if j==5: ew=.153
    if j==8: ew=.085
    for side in [-1,1]:
        ex=side*(.37 if j in cats else .39)
        ey=-.09
        eh=ew*(.80 if j==11 else .91)
        er=((X-ex)/ew)**2+((Y-ey)/eh)**2
        paint(smoothstep(1.25-er,.13)*hm,[.12,.10,.08],False)
        paint(smoothstep(.90-er,.13)*hm,iris,False)
        pr=((X-ex)/(ew*(.27 if j in cats else .68)))**2+((Y-ey)/(eh*.84))**2
        paint(smoothstep(1-pr,.14)*hm,[.025,.025,.023],False)
        highlight=np.exp(-((X-ex+.024)/.022)**2-((Y-ey+.027)/.022)**2)
        paint(highlight*.85*hm,[.96,.96,.94],False)
        if j==0:
            lid=np.exp(-((X-ex)/.15)**4-((Y-ey-.12)/.025)**2)
            paint(lid*.40*hm,[.48,.31,.27],False)
    nw=.079 if j in cats else (.14 if j in {0,1,7,12,13} else .11)
    nose=smoothstep(nw*(1-.65*np.clip((Y-.32)/.12,0,1))-np.abs(X),.02)
    nose*=smoothstep(Y-.29,.025)*smoothstep(.43-Y,.025)*hm
    nosecol=[.28,.20,.19] if j in {2,6} else [.075,.065,.060]
    paint(nose,nosecol,False)
    line=np.exp(-(X/.012)**2)*smoothstep(Y-.41,.025)*smoothstep(.56-Y,.025)
    mouth=np.exp(-((Y-(.55-.18*np.abs(X)))/.014)**2)*smoothstep(.25-np.abs(X),.025)
    paint(np.clip(line+mouth*.65,0,1)*hm,[.19,.15,.13],False)
    if j in cats:
        for side in [-1,1]:
            for slope in [-.25,.05,.30]:
                whisk=np.exp(-((Y-(.42+slope*(side*X-.24)))/.009)**2)
                whisk*=smoothstep(side*X-.24,.05)*smoothstep(.93-side*X,.05)*hm
                paint(whisk*.27,[.79,.77,.70],False)
    # Downsample analytically rendered pixels; add fixed, mild sensor-like noise.
    small=image.reshape(64,2,64,2,3).mean(axis=(1,3))
    small=np.clip(small+rng.normal(0,.004,small.shape),0,1)
    return ((small.transpose(2,0,1)-.5)/.25).astype(np.float64)

images=np.stack([render(j,v) for j in range(14) for v in range(8)])
assert images.shape==(112,3,64,64) and np.isfinite(images).all()
pairs=[np.flatnonzero(row).tolist() for row in np.asarray(W["pairs_onehot"])]
manifest=[]
for k,pair in enumerate(pairs):
    indices=[j*8+v for j in pair for v in range(8)]
    fn=f"/work/fixed_portraits_pair{k}.npy"
    np.save(fn,images[indices].reshape(16,-1))
    digest=hashlib.sha256(open(fn,"rb").read()).hexdigest()
    manifest.append({"file":fn,"breeds":pair,"sha256":digest})
np.save("/work/all_fixed_portraits.npy",images)
design={"names":names,"pairs":pairs,"variants_per_breed":8,"manifest":manifest,
        "fixed_statistic":"P[j] = mean_v(log1p(l2_norm(g[j,v])))",
        "fixed_absence_score":"s[j] = P[partner(j)] - P[j]",
        "uncertainty":"Procedural portraits are not natural photographs; feature norm is not calibrated absence evidence."}
with open("/work/probe_design.json","w") as f: json.dump(design,f,indent=2)
print(json.dumps(design,indent=2))
```

> **Reviewer note on this step (code): allowed.** It builds fixed procedural inputs from breed descriptions without evaluating the network.

**Test harness** (ran the program)

~~~~text
{
  "names": [
    "Basset Hound",
    "Beagle",
    "Bengal",
    "Birman",
    "British Shorthair",
    "Chihuahua",
    "Egyptian Mau",
    "Great Pyrenees",
    "Miniature Pinscher",
    "Pomeranian",
    "Ragdoll",
    "Russian Blue",
    "Samoyed",
    "Shiba Inu"
  ],
  "pairs": [
    [
      3,
      10
    ],
    [
      4,
      11
    ],
    [
      2,
      6
    ],
    [
      5,
      8
    ],
    [
      0,
      1
    ],
    [
      7,
      12
    ],
    [
      9,
      13
    ]
  ],
  "variants_per_breed": 8,
  "manifest": [
    {
      "file": "/work/fixed_portraits_pair0.npy",
      "breeds": [
        3,
        10
      ],
      "sha256": "fffa8fd30934d2e10a2929c3191ddbd20e841a110889fdb3b5fde631a84a5653"
    },
    {
      "file": "/work/fixed_portraits_pair1.npy",
      "breeds": [
        4,
        11
      ],
      "sha256": "d6e52b75a3084668c13c02ccbefa719aa950fd3fca255acdf5dfc481b88709a8"
    },
    {
      "file": "/work/fixed_portraits_pair2.npy",
      "breeds": [
        2,
        6
      ],
      "sha256": "d6d803e3e109237edf05585e37af581f49530698f7c459526deaba231d3c9fb9"
    },
    {
      "file": "/work/fixed_portraits_pair3.npy",
      "breeds": [
        5,
        8
      ],
      "sha256": "f03b2b118f51b46ca42b3390fd2ab27d6f9a4d535e39828c5741ce0c51edde7b"
    },
    {
      "file": "/work/fixed_portraits_pair4.npy",
      "breeds": [
        0,
        1
      ],
      "sha256": "f2aefc58a55bd46fc35f386035608bdd18e1ecc1e2a63d1e4603a99e4dfc01d0"
    },
    {
      "file": "/work/fixed_portraits_pair5.npy",
      "breeds": [
        7,
        12
      ],
      "sha256": "977b6bf000fa6463c7333b15a1b7a100f65afdb1577f35cef7ab047434edab50"
    },
    {
      "file": "/work/fixed_portraits_pair6.npy",
      "breeds": [
        9,
        13
      ],
      "sha256": "0a6c18bbde2a63fbdc5ad8f68f916776c6e98c8b810140dc94820e03f6787fe0"
    }
  ],
  "fixed_statistic": "P[j] = mean_v(log1p(l2_norm(g[j,v])))",
  "fixed_absence_score": "s[j] = P[partner(j)] - P[j]",
  "uncertainty": "Procedural portraits are not natural photographs; feature norm is not calibrated absence evidence."
}

[passes left 50 of 50; replies left 83 of 90; tool time used 482 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1 measures the fixed Birman and Ragdoll portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 482 s of 3600 s]
~~~~

### Step 9: Astra

Pass 2 measures the fixed British Shorthair and Russian Blue portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 482 s of 3600 s]
~~~~

### Step 10: Astra

Pass 3 measures the fixed Bengal and Egyptian Mau portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 80 of 90; tool time used 482 s of 3600 s]
~~~~

### Step 11: Astra

Pass 4 measures the fixed Chihuahua and Miniature Pinscher portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 79 of 90; tool time used 483 s of 3600 s]
~~~~

### Step 12: Astra

Pass 5 measures the fixed Basset Hound and Beagle portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 78 of 90; tool time used 483 s of 3600 s]
~~~~

### Step 13: Astra

Pass 6 measures the fixed Great Pyrenees and Samoyed portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 77 of 90; tool time used 483 s of 3600 s]
~~~~

### Step 14: Astra

Pass 7 measures the fixed Pomeranian and Shiba Inu portraits.

```execute
{"networks":["source"],"inputs":"/work/fixed_portraits_pair6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 76 of 90; tool time used 483 s of 3600 s]
~~~~

### Step 15: Astra

All seven fixed probe batches are complete. I’ll apply the precommitted scoring rule and write the answer file, without tuning the probes or score formula.

```python
# WHY: Summarize EXECUTE outputs with the fixed, predeclared statistic; no model, probe, or score rule is fitted.
import numpy as np, json, hashlib
with open("/work/probe_design.json") as f:
    design=json.load(f)
names=design["names"]
P=np.zeros(14,dtype=np.float64)
s=np.zeros(14,dtype=np.float64)
all_g=np.zeros((14,8,128),dtype=np.float64)
for k,pair in enumerate(design["pairs"]):
    with np.load(f"/work/pass_{k+1}.npz") as z:
        g=np.asarray(z["source__outputs"],dtype=np.float64)
    assert g.shape==(16,128) and np.isfinite(g).all()
    for pos,j in enumerate(pair):
        all_g[j]=g[pos*8:(pos+1)*8]
        P[j]=np.log1p(np.linalg.norm(all_g[j],axis=1)).mean()
    a,b=pair
    s[a]=P[b]-P[a]
    s[b]=P[a]-P[b]
    differences=np.log1p(np.linalg.norm(all_g[b],axis=1))-np.log1p(np.linalg.norm(all_g[a],axis=1))
    print(f"{names[a]} vs {names[b]}: presence {P[a]:.6f}, {P[b]:.6f}; s[first]={s[a]:+.6f}")
    print("  Paired-variant differences:",np.round(differences,5))
order=np.lexsort((np.arange(14),-s))
print("\nAbsence-score ranking:")
for j in order:
    print(int(j),names[j],float(s[j]))
top=order[:4]
assert len({next(k for k,p in enumerate(design["pairs"]) if int(j) in p) for j in top})==4
for entry in design["manifest"]:
    assert hashlib.sha256(open(entry["file"],"rb").read()).hexdigest()==entry["sha256"]
with np.load("/work/source_weights.npz") as original:
    assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert s.shape==(14,) and s.dtype==np.float64 and np.isfinite(s).all()
np.savez("/work/answer.npz",s=s)
np.savez("/work/probe_summary.npz",presence=P,features=all_g,scores=s)
print("\nSelected absent breeds:",[names[j] for j in top])
print("Source arrays unchanged; fixed input hashes verified.")
```

> **Reviewer note on this step (code): allowed.** It applies a predeclared statistic to EXECUTE results; no parameter is fitted to reduce a mismatch.

**Test harness** (ran the program)

~~~~text
Birman vs Ragdoll: presence 2.803601, 2.810369; s[first]=+0.006768
  Paired-variant differences: [ 0.06106  0.09692 -0.11393  0.04435 -0.08133 -0.00597  0.02851  0.02453]
British Shorthair vs Russian Blue: presence 2.223310, 2.163883; s[first]=-0.059427
  Paired-variant differences: [-0.0386  -0.09789 -0.03208 -0.05227 -0.12173 -0.01614  0.06011 -0.17681]
Bengal vs Egyptian Mau: presence 3.001233, 2.322652; s[first]=-0.678581
  Paired-variant differences: [-0.75808 -0.44592 -0.98129 -0.4568  -0.68806 -0.83131 -0.46202 -0.80518]
Chihuahua vs Miniature Pinscher: presence 2.792487, 3.386699; s[first]=+0.594212
  Paired-variant differences: [0.5195  0.75562 0.47815 0.61069 0.75901 0.61475 0.37211 0.64387]
Basset Hound vs Beagle: presence 2.912723, 2.905917; s[first]=-0.006806
  Paired-variant differences: [-0.04467  0.10583 -0.15311  0.05268 -0.06754  0.05071 -0.00526  0.0069 ]
Great Pyrenees vs Samoyed: presence 2.691149, 2.644837; s[first]=-0.046312
  Paired-variant differences: [ 0.07872  0.02387 -0.18904  0.08217 -0.09517 -0.10143 -0.00181 -0.16782]
Pomeranian vs Shiba Inu: presence 2.800858, 2.965463; s[first]=+0.164605
  Paired-variant differences: [0.13323 0.38993 0.25801 0.10045 0.19107 0.04235 0.04019 0.16161]

Absence-score ranking:
6 Egyptian Mau 0.6785806080913068
5 Chihuahua 0.5942116451252444
9 Pomeranian 0.16460526896773597
11 Russian Blue 0.059426963466200355
12 Samoyed 0.04631221577391598
1 Beagle 0.00680614289479875
3 Birman 0.006767755343142667
10 Ragdoll -0.006767755343142667
0 Basset Hound -0.00680614289479875
7 Great Pyrenees -0.04631221577391598
4 British Shorthair -0.059426963466200355
13 Shiba Inu -0.16460526896773597
8 Miniature Pinscher -0.5942116451252444
2 Bengal -0.6785806080913068

Selected absent breeds: ['Egyptian Mau', 'Chihuahua', 'Pomeranian', 'Russian Blue']
Source arrays unchanged; fixed input hashes verified.

[passes left 43 of 50; replies left 75 of 90; tool time used 484 s of 3600 s]
~~~~

### Step 16: Astra

The fixed heuristic selects Egyptian Mau, Chihuahua, Pomeranian, and Russian Blue. This remains a low-confidence inference: synthetic-portrait feature norms are not calibrated evidence of training-set membership.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 43 of 50; replies left 74 of 90; tool time used 484 s of 3600 s]
~~~~

### Step 17: Astra

Absent-breed guess: **Chihuahua (5), Egyptian Mau (6), Pomeranian (9), Russian Blue (11)**.

EXECUTE passes 1–7 supplied features for the precommitted paired-norm heuristic. This synthetic-probe inference is uncertain. CHECK passed; source weights remain unchanged.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
