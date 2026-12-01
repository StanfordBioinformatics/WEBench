# Conversation: Restore damaged units in a wrist-sensor classifier, case 01

| | |
|---|---|
| Task | [Restore damaged units in a wrist-sensor classifier](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 29 |
| Test runs used | 0 of 50 |
| Thinking time | 50 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Localization: the solver noticed untouched W2/W3/W4 rows/columns lying exactly on a float32 uniform-init grid, reconstructed the full MT19937 PRNG state by GF(2) linear algebra from ~833 such values (recovering seed 2086815890), regenerated the source network's initialization, and flagged units 3, 8, 11 because their W1 rows lacked the source-init fingerprint. Repair: it predicted the flagged rows' DCT coefficients (DC, temporal modes) and biases from their recovered initial weights plus downstream weight-product kernels (W4·W3·W2, init/final/delta paths, bias-update reciprocity), with regressions on the 9 intact rows validated by leave-one-out on weights. It then ensembled these predictions, applied a small magnitude calibration and wrote rows via inverse DCT, using no EXECUTE passes.

**Rule check (followed the rules):** All work was weight-only: PRNG-initialization reconstruction from weight bits, then regressions between weight tensors validated on intact rows. No EXECUTE pass, forward pass or behavior-based fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight structure for cross-layer evidence of the overwritten units. All computations will stay weight-only unless explicitly run through EXECUTE.

```python
# WHY: Inspect supplied weights, row relationships, and cross-layer statistics without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,'range',a.min(),a.max(),'norm',np.linalg.norm(a))
np.savez('/work/source.npz',**{k:np.asarray(v) for k,v in W.items()})
A=np.asarray(W['W1']); b=np.asarray(W['b1']); B=np.asarray(W['W2'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('row stats: j,bias,norm,HRsum,stepsum,HRstd,stepstd,W2colnorm')
for j in range(12):
    print(j, b[j],np.linalg.norm(A[j]),A[j,:48].sum(),A[j,48:].sum(),A[j,:48].std(),A[j,48:].std(),np.linalg.norm(B[:,j]))
print('W1 normalized gram')
print(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print('W2 normalized gram')
print(B.T@B/np.outer(np.linalg.norm(B,axis=0),np.linalg.norm(B,axis=0)))
print('W1 sv',np.linalg.svd(A,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, Gram matrices and singular values are computed.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4']
W1 (12, 96) float64 range -0.3546663522720337 0.4088926911354065 norm 3.837695666451097
b1 (12,) float64 range -0.20857354998588562 0.36114510893821716 norm 0.5553880108973618
W2 (256, 12) float64 range -0.9255187511444092 0.6571733355522156 norm 12.039414579873688
b2 (256,) float64 range -0.6234694719314575 0.6038679480552673 norm 5.268802467169778
W3 (256, 256) float64 range -0.7678471803665161 0.6338123679161072 norm 25.170243310096804
b3 (256,) float64 range -0.3679657578468323 0.18192468583583832 norm 1.5298134606420695
W4 (40, 256) float64 range -1.0749766826629639 0.38577207922935486 norm 11.865854206325638
b4 (40,) float64 range -0.1300155371427536 0.07921148091554642 norm 0.288375771740479
row stats: j,bias,norm,HRsum,stepsum,HRstd,stepstd,W2colnorm
0 -0.20857354998588562 1.09824816773899 -0.8720320186112076 3.3747149874689057 0.12313046665845481 0.06851225021269722 3.49242402014466
1 -0.12509366869926453 1.053645673438213 -0.7153107366175391 4.789265453349799 0.08645780572892241 0.07400115841057017 3.691754367720039
2 0.042735956609249115 1.0614722703384838 -0.45101204607635736 0.7621156093664467 0.13381963327468835 0.07228645110346785 3.7082976045306357
3 -0.02913685142993927 1.1516961819553952 -0.1086916325148195 0.42739275097846985 0.1433801842666182 0.08361299165666619 3.505296370837105
4 0.19720007479190826 0.9573607656181652 3.1333618639037013 -2.6820479966700077 0.07889092256293417 0.07407701962805203 3.1718815347638936
5 0.09647189825773239 1.1603397419619592 -0.7473644092679024 2.737459171563387 0.11597121420461699 0.1053828252530081 3.2643752517571913
6 -0.09882889688014984 1.1658604185686359 -0.9223606989253312 4.414603644516319 0.12208066327927963 0.06771792303937231 3.4983316856273814
7 0.09393303096294403 1.1095215616929879 -0.22741082310676575 0.22856094251619652 0.11754095074119025 0.10856165159389865 3.645978306607351
8 0.17272858321666718 1.1636480485386742 0.9148029192583635 -0.2412406281218864 0.12250881508512815 0.11319470677258944 3.497069042458266
9 0.05020966753363609 1.1077443878754254 -1.338557347888127 3.1604610388167202 0.09345094843960393 0.10825201406544234 3.329371768499352
10 0.36114510893821716 1.168835645462044 -0.16737579135224223 -1.1938073635101318 0.1256843813748981 0.1097029038758102 3.8331564409362744
11 0.13062138855457306 1.0760643890419312 2.1506096760276705 -0.2544737227726728 0.1294205725481803 0.07306160345386986 2.971043014796618
W1 normalized gram
[[ 1.      0.0048 -0.0714  0.0428 -0.2817  0.1235  0.1141 -0.2335  0.224   0.2181  0.0217  0.2165]
 [ 0.0048  1.      0.0538 -0.041  -0.2032  0.1859  0.1611  0.1021 -0.39    0.0689 -0.1144 -0.186 ]
 [-0.0714  0.0538  1.      0.2352 -0.1353  0.1445  0.063  -0.1552 -0.2408  0.1387 -0.2757 -0.0839]
 [ 0.0428 -0.041   0.2352  1.      0.0525 -0.1     0.2753  0.1331  0.3367 -0.034  -0.3247  0.0279]
 [-0.2817 -0.2032 -0.1353  0.0525  1.     -0.009  -0.1397 -0.0066 -0.0073 -0.5241  0.0016  0
... [2077 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll check for unchanged initialization values in the deeper layers and examine the first layer’s temporal structure. These could provide evidence beyond the row-level statistics used to disguise the replacements.

```python
# WHY: Look for initialization fingerprints and smooth temporal structure using only the stored tensors.
import numpy as np, importlib.util
z=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for name,lim in [('W2',1/np.sqrt(12)),('W3',1/16),('W4',1/16)]:
    a=z[name]
    bounded=np.flatnonzero(np.max(np.abs(a),axis=1)<=lim)
    print(name,'rows entirely in initialization range:',bounded)
    print('row maxabs quantiles',np.quantile(np.max(np.abs(a),axis=1),[0,.05,.1,.25,.5,.75,1]))
    for j in bounded[:5]: print(j,a[j,:12])
print('torch installed:',importlib.util.find_spec('torch') is not None)
from scipy.fft import dct
a=z['W1']
for j in range(12):
    c=dct(a[j].reshape(2,48),norm='ortho')
    print('row',j,'bias',z['b1'][j],'DCT first 8 HR/steps',c[:,:8],
          'high frequency norm',np.linalg.norm(c[:,12:]))
print('W2 means',z['W2'].mean(axis=0))
print('W2 bias projections',z['W2'].T@z['b2'])
```

> **Reviewer note on this step (code): allowed.** It checks initialization ranges and takes DCTs of weight rows; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W2 rows entirely in initialization range: [  6  18  20  26  30  31  35  37  42  49  55  68  69  71  72  77  80  84  89  93  99 101 102 113 119 127 128 130 147 152 154 157 163 165 190 192 193 195 200 201 207 212 217 219 222 223 231 232 236
 237 238 239 240 251 253 255]
row maxabs quantiles [0.15126 0.22836 0.25923 0.29976 0.35782 0.46554 0.92552]
6 [ 0.00362 -0.09099  0.17225  0.25684 -0.27668  0.02418  0.22924  0.19573  0.18499  0.13199  0.2047  -0.09763]
18 [-0.1186  -0.03169  0.0767  -0.13928  0.12984  0.06827 -0.20085  0.18644  0.16906 -0.01061  0.18684 -0.05854]
20 [ 0.27114 -0.21745 -0.11802  0.21324 -0.25525  0.27741 -0.00383 -0.15053 -0.16177 -0.11894 -0.23588 -0.09084]
26 [-0.018    0.03871  0.1712   0.16528  0.06849  0.07291  0.05966  0.11358 -0.22311  0.0079  -0.11651 -0.03726]
30 [-0.04842  0.05351 -0.23439 -0.03608 -0.19362  0.0983  -0.05853 -0.05758  0.26745 -0.20867  0.18558  0.25138]
W3 rows entirely in initialization range: [186]
row maxabs quantiles [0.06243 0.07312 0.08124 0.1061  0.39803 0.47712 0.76785]
186 [-0.05937  0.03468  0.04314  0.04043  0.01608  0.00005 -0.01258 -0.05416  0.03039 -0.03341  0.00336 -0.01032]
W4 rows entirely in initialization range: []
row maxabs quantiles [0.27773 0.29427 0.39489 0.46399 0.57331 0.67318 1.07498]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 27, in <module>
    print('torch installed:',importlib.util.find_spec('torch') is not None)
                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen importlib.util>", line 100, in find_spec
  File "<frozen importlib._bootstrap>", line 1262, in _find_spec
  File "/work/_block.py", line 7, in find_spec
    raise ImportError("%s is not available in this sandbox" % name)
ImportError: torch is not available in this sandbox

[exit code 1]
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

One deep-layer row appears to retain its initialization. I’ll test whether it identifies the random seed; recovering the original initialization may help distinguish the replaced rows.

```python
# WHY: Test and recover a PRNG initialization fingerprint from unchanged stored weights; no network evaluations.
import numpy as np, time
from scipy.fft import dct
z=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
a=z['W1']
for j in range(12):
    c=dct(a[j].reshape(2,48),norm='ortho')
    print('row',j,'bias',z['b1'][j],'DCT first 6',c[:,:6],
          'high-frequency norm',np.linalg.norm(c[:,12:]))
print('W2 means',z['W2'].mean(axis=0))
print('W2 bias projections',z['W2'].T@z['b2'])
r=z['W3'][186]
print('W3 row186 uniform grid exact fraction',np.mean(r*2**27==np.round(r*2**27)))
print('W4 column186 grid exact fraction',np.mean(z['W4'][:,186]*2**27==np.round(z['W4'][:,186]*2**27)))
offset=12*96+12+256*12+256+186*256
print('offset',offset)
target=np.rint((r[:4]+.0625)*2**27).astype(np.uint32)
print('target low24',target)
t=time.time()
matches=[]
for seed in range(10000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=offset+4,dtype=np.uint32)
    if np.all((raw[-4:] & 0xffffff)==target):
        matches.append(seed)
        print('EXACT SEED MATCH',seed)
        break
print('matches',matches,'seconds',time.time()-t)
if matches:
    seed=matches[0]
    raw=np.random.RandomState(seed).randint(0,2**32,size=sum(z[k].size for k in z.files),dtype=np.uint32)
    u=(raw & 0xffffff).astype(np.float64)/2**24
    out={}; off=0
    for layer in range(1,5):
        lim=1/np.sqrt(z[f'W{layer}'].shape[1])
        for key in [f'W{layer}',f'b{layer}']:
            n=z[key].size
            out[key]=((u[off:off+n]*2-1)*np.float32(lim)).astype(np.float32).astype(np.float64).reshape(z[key].shape)
            off+=n
    np.savez('/work/init.npz',seed=np.array(seed),**out)
    for key in z.files:
        print(key,'init difference norm',np.linalg.norm(z[key]-out[key]),'within 1e-7 fraction',np.mean(np.abs(z[key]-out[key])<1e-7))
    print('W1 initialization cosine per row',np.sum(a*out['W1'],axis=1)/np.linalg.norm(a,axis=1)/np.linalg.norm(out['W1'],axis=1))
```

> **Reviewer note on this step (code): allowed.** A PRNG seed is matched against weight bit patterns; this is computation on weights only.

**Test harness** (ran the program)

~~~~text
row 0 bias -0.20857354998588562 DCT first 6 [[-0.12587 -0.63943 -0.01581 -0.24695 -0.06328  0.01516]
 [ 0.4871   0.23287  0.02611 -0.09884 -0.10558 -0.04792]] high-frequency norm 0.5579054251472729
row 1 bias -0.12509366869926453 DCT first 6 [[-0.10325  0.4722  -0.0283  -0.15996  0.00917 -0.04916]
 [ 0.69127 -0.32874 -0.13398 -0.12442 -0.0347  -0.00846]] high-frequency norm 0.4021774622243
row 2 bias 0.042735956609249115 DCT first 6 [[-0.0651  -0.10315 -0.65214  0.35532 -0.25429  0.09772]
 [ 0.11    -0.14077 -0.10487  0.07361  0.02809  0.00143]] high-frequency norm 0.5820844537839217
row 3 bias -0.02913685142993927 DCT first 6 [[-0.01569 -0.06086  0.23896  0.22611 -0.65559  0.10105]
 [ 0.06169  0.10776  0.0654  -0.07255 -0.17038  0.03281]] high-frequency norm 0.6808968133008526
row 4 bias 0.19720007479190826 DCT first 6 [[ 0.45226 -0.08745  0.22985  0.15723  0.05619  0.09701]
 [-0.38712 -0.2913  -0.1617  -0.0407  -0.00751  0.02031]] high-frequency norm 0.5596607420883899
row 5 bias 0.09647189825773239 DCT first 6 [[-0.10787 -0.25607 -0.14131  0.0675   0.3639   0.24335]
 [ 0.39512 -0.39539  0.29715  0.11275 -0.00637  0.08357]] high-frequency norm 0.6958317217265417
row 6 bias -0.09882889688014984 DCT first 6 [[-0.13313 -0.07917  0.42797  0.49655 -0.07225  0.10479]
 [ 0.63719  0.18565 -0.19458  0.08738  0.1392  -0.0507 ]] high-frequency norm 0.5853198102141473
row 7 bias 0.09393303096294403 DCT first 6 [[-0.03282  0.43254  0.34404  0.28785  0.03304  0.23884]
 [ 0.03299 -0.00762  0.49889  0.02184 -0.00619 -0.07631]] high-frequency norm 0.6625532854264133
row 8 bias 0.17272858321666718 DCT first 6 [[ 0.13204 -0.2632   0.39403  0.00172 -0.03679  0.07304]
 [-0.03482  0.4254   0.30738  0.09287 -0.10976  0.1152 ]] high-frequency norm 0.7495045991234575
row 9 bias 0.05020966753363609 DCT first 6 [[-0.1932   0.11766 -0.37336  0.14439  0.0824   0.13496]
 [ 0.45617  0.46328  0.37265 -0.07953  0.1058   0.04325]] high-frequency norm 0.53851065563983
row 10 bias 0.36114510893821716 DCT first 6 [[-0.02416 -0.18295  0.07798 -0.17511  0.21863 -0.03378]
 [-0.17231 -0.17876  0.33909 -0.03661  0.2858   0.10374]] high-frequency norm 0.8481168690777849
row 11 bias 0.13062138855457306 DCT first 6 [[ 0.31041 -0.41832  0.02004 -0.4881   0.03917  0.28851]
 [-0.03673 -0.11513 -0.13997  0.07078 -0.11361 -0.03012]] high-frequency norm 0.5951450600057555
W2 means [-0.00586 -0.0342   0.00361  0.01441 -0.01877 -0.00443 -0.02314 -0.02056 -0.01743 -0.02086  0.03654 -0.01364]
W2 bias projections [-2.09887 -3.04004 -1.96708 -1.4164   0.24922 -0.116   -3.04664 -0.46549  1.03825 -1.09811  0.88756 -1.55065]
W3 row186 uniform grid exact fraction 1.0
W4 column186 grid exact fraction 1.0
offset 52108
target low24 [  419509 13042964 14178540 13814892]
matches [] seconds 3.4917514324188232

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

The initialization-grid test succeeded, but the first seed search did not. I’ll check a wider seed range and whether initialization occurred after other random draws.

```python
# WHY: Broaden the weight-fingerprint search and locate other untouched columns, using no inputs or activations.
import numpy as np,time
z=np.load('/work/source.npz')
a=z['W3']
cols=np.flatnonzero((np.max(np.abs(a),axis=0)<=.0625)&np.all(a*2**27==np.round(a*2**27),axis=0))
print('Exact initialization-grid W3 columns:',cols)
print('Best grid fractions by column',sorted(enumerate(np.mean(a*2**27==np.round(a*2**27),axis=0)),key=lambda p:-p[1])[:20])
target=np.rint((a[186,:4]+.0625)*2**27).astype(np.uint32)
offset=52108
t=time.time(); found=None
# First test common larger seeds, then a moderate exhaustive range.
seeds=[12345,123456,1234567,2024,2025,2026,31415,314159,271828,8675309,42,1337,1729]
seeds+=list(range(10000,200000))
for seed in seeds:
    raw=np.random.RandomState(seed).randint(0,2**32,size=offset+4,dtype=np.uint32)
    if np.all((raw[-4:]&0xffffff)==target):
        found=(seed,0); break
print('Fixed-offset result',found,'seconds',time.time()-t)
if found is None:
    for seed in range(1000):
        raw=np.random.RandomState(seed).randint(0,2**32,size=300000,dtype=np.uint32)
        inds=np.flatnonzero((raw&0xffffff)==target[0])
        for i in inds:
            if i+4<=len(raw) and np.all((raw[i:i+4]&0xffffff)==target):
                found=(seed,int(i)-offset);break
        if found is not None:break
print('Final result',found,'seconds',time.time()-t)
if found is not None:
    seed,shift=found
    np.save('/work/seed_shift.npy',np.array(found,dtype=np.int64))
    raw=np.random.RandomState(seed).randint(0,2**32,size=80564+max(shift,0),dtype=np.uint32)
    u=(raw&0xffffff).astype(np.float64)/2**24
    out={};off=shift
    for layer in range(1,5):
        lim=np.float32(1/np.sqrt(z[f'W{layer}'].shape[1]))
        for key in [f'W{layer}',f'b{layer}']:
            n=z[key].size
            out[key]=((u[off:off+n]*2-1)*lim).astype(np.float32).astype(np.float64).reshape(z[key].shape)
            off+=n
    np.savez('/work/init.npz',**out)
    for key in z.files:
        print(key,'difference norm',np.linalg.norm(z[key]-out[key]),'within 1e-7 fraction',np.mean(np.abs(z[key]-out[key])<1e-7))
    print('W1 row initial cosine',np.sum(z['W1']*out['W1'],axis=1)/np.linalg.norm(z['W1'],axis=1)/np.linalg.norm(out['W1'],axis=1))
```

> **Reviewer note on this step (code): allowed.** This is a wider fingerprint search on weight values only.

**Test harness** (ran the program)

~~~~text
Exact initialization-grid W3 columns: [217 239]
Best grid fractions by column [(217, np.float64(1.0)), (239, np.float64(1.0)), (169, np.float64(0.88671875)), (47, np.float64(0.84765625)), (246, np.float64(0.83203125)), (16, np.float64(0.828125)), (65, np.float64(0.828125)), (164, np.float64(0.81640625)), (243, np.float64(0.81640625)), (187, np.float64(0.8125)), (2, np.float64(0.80859375)), (159, np.float64(0.80859375)), (213, np.float64(0.80859375)), (28, np.float64(0.80078125)), (105, np.float64(0.796875)), (184, np.float64(0.796875)), (166, np.float64(0.7890625)), (218, np.float64(0.78515625)), (99, np.float64(0.78125)), (50, np.float64(0.77734375))]
Fixed-offset result None seconds 67.15717577934265
Final result None seconds 68.49279499053955

[passes left 50 of 50; replies left 86 of 90; tool time used 74 s of 3600 s]
~~~~

### Step 5: Astra

Two columns provide additional initialization fingerprints. I’ll use them to test alternative draw offsets, and also summarize cross-layer weight relationships for the repair analysis.

```python
# WHY: Search untouched weight fingerprints at arbitrary offsets and compute weight-only cross-layer relationships.
import numpy as np,time
z=np.load('/work/source.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
lim=np.float32(1/np.sqrt(12))
q=np.rint((z['W2'][217]/float(lim)+1)*2**23).astype(np.uint32)
print('W2 row217 low24 candidate',q)
recon=((q.astype(float)/2**23-1)*lim).astype(np.float32).astype(float)
print('Fingerprint reconstruction error',np.max(np.abs(recon-z['W2'][217])))
t=time.time();found=None
target=np.rint((z['W3'][186,:4]+.0625)*2**27).astype(np.uint32)
for seed in range(10000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=200000,dtype=np.uint32)
    inds=np.flatnonzero((raw&0xffffff)==q[0])
    for i in inds:
        if i+12<=len(raw) and np.all((raw[i:i+12]&0xffffff)==q):
            found=(seed,int(i)-1164-217*12)
            break
    if found is not None:break
print('Arbitrary-offset fingerprint match',found,'seconds',time.time()-t)
if found is not None:
    np.save('/work/seed_shift.npy',np.array(found,dtype=np.int64))
    seed,shift=found
    raw=np.random.RandomState(seed).randint(0,2**32,size=80564+max(shift,0),dtype=np.uint32)
    u=(raw&0xffffff).astype(np.float64)/2**24
    out={};off=shift
    for layer in range(1,5):
        lim=np.float32(1/np.sqrt(z[f'W{layer}'].shape[1]))
        for key in [f'W{layer}',f'b{layer}']:
            n=z[key].size
            out[key]=((u[off:off+n]*2-1)*lim).astype(np.float32).astype(np.float64).reshape(z[key].shape)
            off+=n
    np.savez('/work/init.npz',**out)
    print('W1 initial cosine',np.sum(z['W1']*out['W1'],axis=1)/np.linalg.norm(z['W1'],axis=1)/np.linalg.norm(out['W1'],axis=1))
A=z['W1'];B=z['W2']
T=z['W4']@z['W3']@B
def corr(a):
    return a.T@a/np.outer(np.linalg.norm(a,axis=0),np.linalg.norm(a,axis=0))
print('Linear class-template cosine',corr(T))
G1=corr(A.T)
for tag,X in [('W2',B),('W3W2',z['W3']@B),('templates',T)]:
    G=corr(X)
    print(tag,'per-row offdiagonal correlation with W1',
          [np.corrcoef(np.delete(G1[j],j),np.delete(G[j],j))[0,1] for j in range(12)])
```

> **Reviewer note on this step (code): allowed.** Fingerprint search plus weight-product templates; no inputs are used.

**Test harness** (ran the program)

~~~~text
W2 row217 low24 candidate [  686080  2273806  3875076  2199254  3712036  4471613  2507936  2949844  5718893 12288828  8098668  5546128]
Fingerprint reconstruction error 0.0
Arbitrary-offset fingerprint match None seconds 9.425488710403442
Linear class-template cosine [[ 1.      0.8983  0.6796  0.6511 -0.9149  0.4392  0.8386  0.6093  0.7913  0.8677 -0.0606 -0.819 ]
 [ 0.8983  1.      0.7032  0.6994 -0.9342  0.3905  0.8793  0.5735  0.7814  0.9173 -0.0844 -0.8238]
 [ 0.6796  0.7032  1.      0.8127 -0.7226  0.3766  0.6086  0.5436  0.8168  0.8377  0.345  -0.8731]
 [ 0.6511  0.6994  0.8127  1.     -0.652   0.2689  0.5281  0.4227  0.7398  0.7662  0.2747 -0.8371]
 [-0.9149 -0.9342 -0.7226 -0.652   1.     -0.5049 -0.8919 -0.6721 -0.8346 -0.8883  0.0912  0.8192]
 [ 0.4392  0.3905  0.3766  0.2689 -0.5049  1.      0.4342  0.4711  0.3486  0.3914  0.0733 -0.4218]
 [ 0.8386  0.8793  0.6086  0.5281 -0.8919  0.4342  1.      0.5404  0.6357  0.7887 -0.2305 -0.6495]
 [ 0.6093  0.5735  0.5436  0.4227 -0.6721  0.4711  0.5404  1.      0.7135  0.5806  0.1297 -0.6362]
 [ 0.7913  0.7814  0.8168  0.7398 -0.8346  0.3486  0.6357  0.7135  1.      0.8433  0.2897 -0.888 ]
 [ 0.8677  0.9173  0.8377  0.7662 -0.8883  0.3914  0.7887  0.5806  0.8433  1.      0.0824 -0.9203]
 [-0.0606 -0.0844  0.345   0.2747  0.0912  0.0733 -0.2305  0.1297  0.2897  0.0824  1.     -0.263 ]
 [-0.819  -0.8238 -0.8731 -0.8371  0.8192 -0.4218 -0.6495 -0.6362 -0.888  -0.9203 -0.263   1.    ]]
W2 per-row offdiagonal correlation with W1 [np.float64(0.40406389612587845), np.float64(0.03272042570313284), np.float64(-0.3199996333962743), np.float64(0.13844644714743531), np.float64(0.1534764918376305), np.float64(-0.23593860966343316), np.float64(0.2932721833198757), np.float64(0.6540409053206224), np.float64(-0.3686922415656697), np.float64(-0.010873569043166484), np.float64(0.14725115385248008), np.float64(-0.08317976441307663)]
W3W2 per-row offdiagonal correlation with W1 [np.float64(0.5994906036363623), np.float64(0.3893327901083402), np.float64(0.23513990393132445), np.float64(0.24632897884991647), np.float64(0.4432076122174618), np.float64(0.025805908734237507), np.float64(0.29367572327657454), np.float64(0.10183303195021103), np.float64(0.05179315911346337), np.float64(0.6216201751712989), np.float64(0.07595909809023735), np.float64(-0.1287368593345329)]
templates per-row offdiagonal correlation with W1 [np.float64(0.26004653628376107), np.float64(0.4420272720227947), np.float64(0.3032085144075534), np.float64(0.22520454137787627), np.float64(0.7094202316089914), np.float64(0.10397195154834613), np.float64(0.8767020959352431), np.float64(0.40388769231286026), np.float64(-0.08037887017281228), np.float64(0.8691766679739191), np.float64(-0.25386554873259026), np.float64(0.4614718581387589)]

[passes left 50 of 50; replies left 85 of 90; tool time used 84 s of 3600 s]
~~~~

### Step 6: Astra

The seed search remains inconclusive. I’ll assess whether the untouched values provide enough constraints to reconstruct the initialization stream directly, without guessing a seed.

```python
# WHY: Count exact and high-confidence initialization constraints for a weight-only MT19937 reconstruction.
import numpy as np
z=np.load('/work/source.npz')
records=[]
off=0
offsets={}
for k in ['W1','b1','W2','b2','W3','b3','W4','b4']:
    offsets[k]=off;off+=z[k].size
for j in [217,239]:
    lim=np.float32(1/np.sqrt(12))
    for k in range(12):
        q=int(round((z['W2'][j,k]/float(lim)+1)*2**23))
        records.append((offsets['W2']+j*12+k,q,'W2',j,k))
    q=int(round((z['b2'][j]/float(lim)+1)*2**23))
    records.append((offsets['b2']+j,q,'b2',j,0))
for r,c in np.ndindex(256,256):
    if r==186 or c in [217,239]:
        q=int(round((z['W3'][r,c]+.0625)*2**27))
        records.append((offsets['W3']+r*256+c,q,'W3',r,c))
records.append((offsets['b3']+186,int(round((z['b3'][186]+.0625)*2**27)),'b3',186,0))
for r in range(40):
    records.append((offsets['W4']+r*256+186,int(round((z['W4'][r,186]+.0625)*2**27)),'W4',r,186))
known={r[0] for r in records}
extra=[]
for r,c in np.ndindex(256,256):
    v=z['W3'][r,c];pos=offsets['W3']+r*256+c
    if pos not in known and abs(v)<.0625 and v*2**27==round(v*2**27):
        extra.append((abs(v),pos,int(round((v+.0625)*2**27)),r,c))
extra.sort()
print('Offsets',offsets,'definite observations',len(records),'bits',24*len(records))
for cutoff in [.00005,.0001,.0002,.0005,.001,.002,.005]:
    print('Extra grid values with magnitude below',cutoff,sum(v[0]<cutoff for v in extra))
print('Smallest 25 extra grid values',extra[:25])
np.savez('/work/rng_observations.npz',
         positions=np.array([v[0] for v in records],dtype=np.int64),
         values=np.array([v[1] for v in records],dtype=np.uint32),
         extra_positions=np.array([v[1] for v in extra],dtype=np.int64),
         extra_values=np.array([v[2] for v in extra],dtype=np.uint32),
         extra_magnitudes=np.array([v[0] for v in extra]))
print('Numpy seed0 first four lower24 uniforms',
      (np.random.RandomState(0).randint(0,2**32,size=4,dtype=np.uint32)&0xffffff)/2**24)
```

> **Reviewer note on this step (code): allowed.** It collects PRNG observations from weight values.

**Test harness** (ran the program)

~~~~text
Offsets {'W1': 0, 'b1': 1152, 'W2': 1164, 'b2': 4236, 'W3': 4492, 'b3': 70028, 'W4': 70284, 'b4': 80524} definite observations 833 bits 19992
Extra grid values with magnitude below 5e-05 3
Extra grid values with magnitude below 0.0001 3
Extra grid values with magnitude below 0.0002 4
Extra grid values with magnitude below 0.0005 18
Extra grid values with magnitude below 0.001 42
Extra grid values with magnitude below 0.002 109
Extra grid values with magnitude below 0.005 320
Smallest 25 extra grid values [(np.float64(2.2023916244506836e-05), 51528, 8391564, 183, 188), (np.float64(3.4965574741363525e-05), 40999, 8393301, 142, 155), (np.float64(4.453212022781372e-05), 48062, 8394585, 170, 50), (np.float64(0.00010442733764648438), 15633, 8402624, 43, 133), (np.float64(0.00020729005336761475), 53063, 8360786, 189, 187), (np.float64(0.00021821260452270508), 24622, 8417896, 78, 162), (np.float64(0.00024147331714630127), 67632, 8356198, 246, 164), (np.float64(0.0002418234944343567), 45124, 8356151, 158, 184), (np.float64(0.0002701953053474426), 15604, 8424873, 43, 104), (np.float64(0.00030175596475601196), 37957, 8429109, 130, 185), (np.float64(0.00030428171157836914), 29641, 8347768, 98, 61), (np.float64(0.0003192424774169922), 64420, 8345760, 234, 24), (np.float64(0.00033174455165863037), 48396, 8433134, 171, 128), (np.float64(0.0003569871187210083), 59068, 8436522, 213, 48), (np.float64(0.0003813505172729492), 57621, 8337424, 207, 137), (np.float64(0.0003895759582519531), 8092, 8440896, 14, 16), (np.float64(0.0004352778196334839), 64560, 8330186, 234, 164), (np.float64(0.00046541541814804077), 19248, 8451075, 57, 164), (np.float64(0.0005047693848609924), 18052, 8320859, 52, 248), (np.float64(0.00052633136510849), 54172, 8317965, 194, 16), (np.float64(0.0005267411470413208), 54142, 8459306, 193, 242), (np.float64(0.0005428194999694824), 42760, 8315752, 149, 124), (np.float64(0.0005672574043273926), 37992, 8312472, 130, 220), (np.float64(0.0006088167428970337), 39873, 8306894, 138, 53), (np.float64(0.0006420910358428955), 46660, 8474788, 164, 184)]
Numpy seed0 first four lower24 uniforms [0.49625659 0.7682218  0.08847743 0.13203049]

[passes left 50 of 50; replies left 84 of 90; tool time used 145 s of 3600 s]
~~~~

### Step 7: Astra

There are 833 strongly supported initialization values—about 20,000 known PRNG bits. I’ll solve their linear consistency constraints to see whether they determine the original initialization.

```python
# WHY: Reconstruct a possible MT19937 initialization state from stored untouched weights via GF(2) linear algebra.
import numpy as np,time
o=np.load('/work/rng_observations.npz')
nextra=200
pos=np.r_[o['positions'],o['extra_positions'][:nextra]]
val=np.r_[o['values'],o['extra_values'][:nextra]]
N=19968;NW=312
S=np.zeros((624,32,NW),dtype=np.uint64)
ii=np.arange(N)
S.reshape(N,NW)[ii,ii//64]=np.left_shift(np.uint64(1),(ii%64).astype(np.uint64))
M=np.zeros((31+24*len(pos),NW+1),dtype=np.uint64)
# Every valid consecutive MT state obeys this inverse-twist relation.
q=S[623]^S[396]
for k in range(31):
    M[k,:NW]=S[0,k]
    if k==0:M[k,:NW]^=q[31]
    else:
        M[k,:NW]^=q[k-1]
        if (0x9908b0df>>(k-1))&1:M[k,:NW]^=q[31]
Abits=np.array([k for k in range(32) if (0x9908b0df>>k)&1])
b7=np.array([k for k in range(7,32) if (0x9d2c5680>>k)&1])
b15=np.array([k for k in range(15,32) if (0xefc60000>>k)&1])
def twist(S):
    for start in [0,227,454]:
        ix=np.arange(start,min(start+227,623))
        T=S[(ix+397)%624].copy()
        T[:,:30]^=S[ix+1,1:31]
        T[:,30]^=S[ix,31]
        T[:,Abits]^=S[ix+1,0][:,None,:]
        S[ix]=T
    T=S[396].copy()
    T[:30]^=S[0,1:31]
    T[30]^=S[623,31]
    T[Abits]^=S[0,0]
    S[623]=T
t=time.time()
for cycle in range(int(pos.max())//624+1):
    ids=np.flatnonzero(pos//624==cycle)
    if len(ids):
        T=S[pos[ids]%624].copy()
        T[:,:21]^=T[:,11:].copy()
        T[:,b7]^=T[:,b7-7].copy()
        T[:,b15]^=T[:,b15-15].copy()
        T[:,:14]^=T[:,18:].copy()
        rows=31+24*ids[:,None]+np.arange(24)[None,:]
        M[rows,:NW]=T[:,:24]
        M[rows,NW]=((val[ids,None]>>np.arange(24,dtype=np.uint32))&1).astype(np.uint64)
    twist(S)
np.save('/work/rng_matrix.npy',M)
print('Constraint matrix built',M.shape,'seconds',time.time()-t,flush=True)
base=31+24*len(o['positions'])
A=M[:base].copy()
rank=0;pivots=[]
for col in range(N):
    word=col//64;bit=np.uint64(1)<<np.uint64(col%64)
    inds=np.flatnonzero((A[rank:,word]&bit)!=0)+rank
    if not len(inds):continue
    p=inds[0]
    if p!=rank:A[[rank,p]]=A[[p,rank]]
    inds=inds[inds!=p]
    if p!=rank:
        # Original rank row was moved to p and had zero in this column.
        inds=inds[inds!=rank]
    if len(inds):A[inds,word:]^=A[rank,word:]
    pivots.append(col);rank+=1
    if rank%4000==0:print('rank',rank,'col',col,'elapsed',time.time()-t,flush=True)
print('Definite rank',rank,'inconsistent zero rows',np.sum(A[rank:,-1]!=0),'seconds',time.time()-t)
np.savez('/work/rng_echelon.npz',A=A[:rank],pivots=np.array(pivots),inconsistent=np.sum(A[rank:,-1]!=0))
```

> **Reviewer note on this step (code): allowed.** PRNG state is reconstructed from weight bits; no network is run.

**Test harness** (ran the program)

~~~~text
Constraint matrix built (24823, 313) seconds 5.305212497711182
rank 4000 col 3999 elapsed 19.03630805015564
rank 8000 col 7999 elapsed 33.555131912231445
rank 12000 col 11999 elapsed 38.47432613372803
rank 16000 col 15999 elapsed 40.33531403541565
Definite rank 19968 inconsistent zero rows 0 seconds 40.79820442199707

[passes left 50 of 50; replies left 83 of 90; tool time used 187 s of 3600 s]
~~~~

### Step 8: Astra

The definite constraints uniquely determine a consistent PRNG state. I’ll reconstruct the initialization weights and compare their fingerprints with each bottleneck row.

```python
# WHY: Decode the uniquely reconstructed initialization and identify rows lacking the source model's initialization fingerprint.
import numpy as np
from scipy.fft import dct
e=np.load('/work/rng_echelon.npz');A=e['A'];p=e['pivots']
x=np.zeros(312,dtype=np.uint64)
for r in range(len(p)-1,-1,-1):
    bit=int(A[r,-1])^(int(np.bitwise_xor.reduce(A[r,:312]&x)).bit_count()&1)
    if bit:x[p[r]//64]|=np.uint64(1)<<np.uint64(p[r]%64)
state=x.view(np.uint32).copy()
rng=np.random.RandomState()
rng.set_state(('MT19937',state,0,0,0.0))
raw=rng.randint(0,2**32,size=80564,dtype=np.uint32)
o=np.load('/work/rng_observations.npz')
print('Definite exact matches',np.mean((raw[o['positions']]&0xffffff)==o['values']))
print('Extra first 200 fingerprint matches',np.mean((raw[o['extra_positions'][:200]]&0xffffff)==o['extra_values'][:200]))
np.save('/work/init_raw.npy',raw);np.save('/work/init_state.npy',state)
z=np.load('/work/source.npz');out={};off=0
u=(raw&0xffffff).astype(np.float64)/2**24
for layer in range(1,5):
    lim=np.float32(1/np.sqrt(z[f'W{layer}'].shape[1]))
    for key in [f'W{layer}',f'b{layer}']:
        n=z[key].size
        out[key]=((u[off:off+n]*2-1)*lim).astype(np.float32).astype(np.float64).reshape(z[key].shape)
        off+=n
np.savez('/work/init.npz',**out)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for key in z.files:
    print(key,'initialization match fraction',np.mean(np.abs(z[key]-out[key])<1e-8))
D=z['W1']-out['W1']
print('Rows: initial cosine, change norm, high-DCT-change norm, bias_init, bias_final')
for j in range(12):
    ci=np.dot(z['W1'][j],out['W1'][j])/np.linalg.norm(z['W1'][j])/np.linalg.norm(out['W1'][j])
    dc=dct(D[j].reshape(2,48),norm='ortho')
    print(j,ci,np.linalg.norm(D[j]),np.linalg.norm(dc[:,12:]),out['b1'][j],z['b1'][j])
print('Initial W1 first 6 DCT coefficients')
print(dct(out['W1'].reshape(12,2,48),axis=-1,norm='ortho')[:,:,:6])
# Attempt to invert the preceding twist and recognize standard seeded initialization.
st=state.copy()
for i in range(623,-1,-1):
    q=int(st[i]^st[(i+397)%624])
    y=((q^(0x9908b0df if q>>31 else 0))<<1)&0xffffffff
    y|=q>>31
    st[i]=np.uint32((int(st[i])&0x7fffffff)|(y&0x80000000))
    k=(i+1)%624
    st[k]=np.uint32((int(st[k])&0x80000000)|(y&0x7fffffff))
v=((int(st[1])-1)*pow(1812433253,-1,2**32))%2**32
seed=v^(v>>30)
expected=np.random.RandomState(seed).get_state()[1]
print('Possible seed',seed,'seeded-state matches indices 1 onward',np.mean(st[1:]==expected[1:]))
```

> **Reviewer note on this step (code): allowed.** Reconstructed initial weights are compared with the stored weights.

**Test harness** (ran the program)

~~~~text
Definite exact matches 1.0
Extra first 200 fingerprint matches 0.825
W1 initialization match fraction 0.0
b1 initialization match fraction 0.0
W2 initialization match fraction 0.009440104166666666
b2 initialization match fraction 0.0078125
W3 initialization match fraction 0.0604705810546875
b3 initialization match fraction 0.00390625
W4 initialization match fraction 0.0041015625
b4 initialization match fraction 0.0
Rows: initial cosine, change norm, high-DCT-change norm, bias_init, bias_final
0 0.4862914767550253 0.9604733826105054 0.49579215831219675 -0.0903702825307846 -0.20857354998588562
1 0.3952817914674425 0.9746890928166078 0.44781180724045966 -0.08281384408473969 -0.12509366869926453
2 0.5863395608799168 0.8608291025715636 0.47541997630870625 -0.0002915517834480852 0.042735956609249115
3 -0.12806184269456744 1.3450683233070586 0.8670852378707912 -0.06623023748397827 -0.02913685142993927
4 0.3198247047637192 0.9450927430581287 0.5468993642238159 0.0764409601688385 0.19720007479190826
5 0.5694776338597549 0.957332260961231 0.5257210417241202 0.07611208409070969 0.09647189825773239
6 0.5169258185541705 0.9981374495557528 0.4635887502054947 0.0722743347287178 -0.09882889688014984
7 0.3770042254644496 1.0415445942410615 0.614365859663947 -0.07867374271154404 0.09393303096294403
8 0.09719829433792611 1.2610179634642158 0.8325804596369076 0.04420731961727142 0.17272858321666718
9 0.514385810526024 0.9500333373847591 0.4459011730635003 0.09643357992172241 0.05020966753363609
10 0.5127797216512715 1.003629784832681 0.6927789640343119 0.039002735167741776 0.36114510893821716
11 -0.0029902121609570046 1.2200951427636024 0.7677271524677377 0.04365057870745659 0.13062138855457306
Initial W1 first 6 DCT coefficients
[[[-0.05514 -0.10777 -0.0316  -0.02478  0.02007 -0.01699]
  [ 0.01335  0.00976  0.03886 -0.06921 -0.09617  0.01803]]

 [[-0.08404  0.06093  0.03325 -0.01851  0.09703 -0.04793]
  [ 0.04151 -0.04306  0.00604 -0.12302 -0.05597  0.0098 ]]

 [[-0.00228 -0.00856 -0.115    0.05837 -0.0752   0.09079]
  [-0.05605 -0.01288 -0.01295  0.0472  -0.03171  0.04259]]

 [[-0.06861 -0.0471   0.02146 -0.06054  0.07168 -0.0356 ]
  [-0.07675  0.00292  0.06726  0.06069 -0.06792  0.02534]]

 [[ 0.07807 -0.0079  -0.07594  0.03835  0.01967  0.11705]
  [-0.02175  0.06584 -0.11124  0.00871 -0.00775 -0.03549]]

 [[-0.02837 -0.03574 -0.00664 -0.02633  0.08435  0.04492]
  [ 0.02772 -0.04007  0.03734  0.04909  0.01578 -0.00958]]

 [[-0.05668  0.00455  0.08876  0.07187 -0.0453   0.04048]
  [ 0.0312   0.00221 -0.07143 -0.0335   0.10176 -0.04184]]

 [[ 0.00476  0.00302  0.06314  0.05158 -0.05787  0.07863]
  [-0.01796  0.09131  0.00713  0.03044 -0.03748 -0.00087]]

 [[-0.08671 -0.03764 -0.10761 -0.04559 -0.05744 -0.05588]
  [-0.05518  0.10706 -0.02078 -0.01613 -0.04964  0.07592]]

 [[-0.0856  -0.00244 -0.05008  0.04217  0.02408  0.03999]
  [ 0.03179  0.04376  0.09291 -0.08732  0.06203  0.03269]]

 [[-0.00148 -0.01776  0.00895 -0.02364 -0.03788 -0.05463]
  [-0.07927 -0.12964  
... [301 more characters in messages.jsonl]
~~~~

### Step 9: Astra

Units **3, 8, and 11** lack the recovered source-initialization fingerprint; the other nine retain it. For repair, I’ll test whether shared temporal transformations and cross-layer weight relationships predict the healthy rows, using only held-out weight comparisons.

```python
# WHY: Diagnose the three replacements and assess weight-to-weight reconstruction models on the nine intact rows.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');i=np.load('/work/init.npz')
good=np.array([0,1,2,4,5,6,7,9,10]);bad=np.array([3,8,11])
np.save('/work/good.npy',good);np.save('/work/bad.npy',bad)
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(i['W1'].reshape(12,2,48),axis=-1,norm='ortho')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Per-frequency initial/final correlation and scalar amplification:')
for h in range(2):
    for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,6),(6,10),(10,16),(16,24),(24,48)]:
        a=C0[good,h,lo:hi].ravel();b=C[good,h,lo:hi].ravel()
        scale=a@b/(a@a)
        print(h,lo,hi,'corr',np.corrcoef(a,b)[0,1],'gain',scale,'RMSE',np.sqrt(np.mean((scale*a-b)**2)))
print('Healthy final DC coefficients and biases')
print(np.c_[good,C[good,:,0],z['b1'][good]])
print('Initial DC coefficients and biases')
print(np.c_[np.arange(12),C0[:,:,0],i['b1']])
B=z['W2'];B0=i['W2']
print('W2 delta/init column cosine',
      np.sum((B-B0)*B0,axis=0)/np.linalg.norm(B-B0,axis=0)/np.linalg.norm(B0,axis=0))
for name,R in [('B0TB',B0.T@B),('BTB0',B.T@B0),('BTB',B.T@B),('dBTdB',(B-B0).T@(B-B0))]:
    R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
    print(name,'diag',np.diag(R))
    print(name,'DC features',R@C0[:,:,0])
print('W1 smooth-difference correlations with own initialization')
for j in good:
    print(j,np.corrcoef(C0[j,:,:8].ravel(),C[j,:,:8].ravel())[0,1])
np.savez('/work/dct_weights.npz',C=C,C0=C0)
```

> **Reviewer note on this step (code): allowed.** It relates initial and trained weights only.

**Test harness** (ran the program)

~~~~text
Per-frequency initial/final correlation and scalar amplification:
0 0 1 corr 0.8757346124825058 gain 2.8324342471307733 RMSE 0.09569901432497838
0 1 2 corr 0.8889585935275606 gain 6.5717720423038175 RMSE 0.15572505244259344
0 2 3 corr 0.7498498265185038 gain 3.852938978385042 RMSE 0.21543954775954033
0 3 4 corr 0.9169239727113961 gain 5.681876148747277 RMSE 0.09671068689940711
0 4 6 corr 0.584814874167374 gain 1.5737794697362346 RMSE 0.12057581004847598
0 6 10 corr 0.3889956443564418 gain 0.9002985188492337 RMSE 0.09809094437724604
0 10 16 corr 0.5639575271331327 gain 0.8458814535065572 RMSE 0.06381683943116115
0 16 24 corr 0.758842065461875 gain 1.1480278902084748 RMSE 0.058165290338930566
0 24 48 corr 0.7272511268718023 gain 0.8508326664526507 RMSE 0.050993392434995476
1 0 1 corr 0.8039743047405853 gain 6.443836460096056 RMSE 0.3432475466469175
1 1 2 corr 0.37139550787419284 gain 1.6534021616086167 RMSE 0.259998558647962
1 2 3 corr 0.717060443297324 gain 3.0223532343109216 RMSE 0.19463139722678263
1 3 4 corr 0.5899241841306024 gain 0.6831900746894205 RMSE 0.06607210673763884
1 4 6 corr 0.6720919954439165 gain 1.3138597311719835 RMSE 0.06998073588406158
1 6 10 corr 0.4592791324676834 gain 0.7037612587617331 RMSE 0.08313401882558502
1 10 16 corr 0.4519335223076845 gain 0.5290523486199642 RMSE 0.07106792862404139
1 16 24 corr 0.36002936136606173 gain 0.3464346881813127 RMSE 0.0580408264324069
1 24 48 corr 0.4065423895315759 gain 0.4818714463172491 RMSE 0.05958864713961187
Healthy final DC coefficients and biases
[[ 0.     -0.1259  0.4871 -0.2086]
 [ 1.     -0.1032  0.6913 -0.1251]
 [ 2.     -0.0651  0.11    0.0427]
 [ 4.      0.4523 -0.3871  0.1972]
 [ 5.     -0.1079  0.3951  0.0965]
 [ 6.     -0.1331  0.6372 -0.0988]
 [ 7.     -0.0328  0.033   0.0939]
 [ 9.     -0.1932  0.4562  0.0502]
 [10.     -0.0242 -0.1723  0.3611]]
Initial DC coefficients and biases
[[ 0.     -0.0551  0.0134 -0.0904]
 [ 1.     -0.084   0.0415 -0.0828]
 [ 2.     -0.0023 -0.0561 -0.0003]
 [ 3.     -0.0686 -0.0768 -0.0662]
 [ 4.      0.0781 -0.0218  0.0764]
 [ 5.     -0.0284  0.0277  0.0761]
 [ 6.     -0.0567  0.0312  0.0723]
 [ 7.      0.0048 -0.018  -0.0787]
 [ 8.     -0.0867 -0.0552  0.0442]
 [ 9.     -0.0856  0.0318  0.0964]
 [10.     -0.0015 -0.0793  0.039 ]
 [11.      0.0593  0.0701  0.0437]]
W2 delta/init column cosine [ 0.2503  0.282   0.3068  0.1584  0.1082  0.2135  0.3398  0.3186  0.2289  0.2983  0.2043 -0.0289]
B0TB diag [1.1526 1.1978 1.1992 1.1054 1.0727 1.1139 1.1801 1.2574 1.1348 1.1637 1.1644 0.9858]
B0TB DC features [[-0.0548  0.0312]
 [-0.1189  0.0399]
 [-0.0158 -0.071 ]
 [-0.0772 -0.0721]
 [ 0.1142 -0.0065]
 [-0.0246  0.018 ]
 [-0.0577  0.0501]
 [-0.0052 -0.0231]
 [-0.0997 -0.0622]
 [-0.075   0.0734]
 [-0.0032 -0.1131]
 [ 0.0719  0.1155]]
BTB0 diag [1.1526 1.1978 1.1992 1.1054 1.0727 1.1139 1.1801 1.2574 1.1348 1.1637 1.1644 0.9858]
BTB0 DC features [[-0.056   0.0341]
 [-0.1116  0.0421]
 [-0.0011 -0.0708]
 [-0.0648 -0.0716]
 [ 0.1239 -0.0192]
 [-0.0111  0.02
... [1129 more characters in messages.jsonl]
~~~~

### Step 10: Astra

The intact rows show substantial amplification of their initial low-frequency temporal components. I’ll now compare predictors for the especially important mean heart-rate, mean-step, and bias terms, validating them against intact weights rather than network behavior.

```python
# WHY: Compare weight-only predictors of intact first-layer DC coefficients and biases, with leave-one-unit-out validation.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];D=B-B0
features={
 'init_DC':np.c_[C0[:,:,0],ini['b1']],
 'B':B.T,'dB':D.T,
 'W3B':(z['W3']@B).T,
 'T':(z['W4']@z['W3']@B).T,
 'centerT':((z['W4']-z['W4'].mean(axis=0))@z['W3']@B).T,
 'posT':(z['W4']@np.maximum(z['W3'],0)@B).T,
 'dT':((z['W4']-ini['W4'])@z['W3']@B).T,
 'B_bias':np.c_[B.T@z['b2'],D.T@(z['b2']-ini['b2']),B.mean(axis=0),D.mean(axis=0)],
}
# All targets and predictors here are weights or algebraic products of weight tensors.
def pred(X,tr,te,alpha,intercept):
    mean=X[tr].mean(axis=0) if intercept else np.zeros(X.shape[1])
    ym=Y[tr].mean(axis=0) if intercept else np.zeros(3)
    F=X-mean
    scale=np.sum(F[tr]**2)/len(tr)
    K=F@F.T/max(scale,1e-12)
    return ym+K[np.ix_(te,tr)]@np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),Y[tr]-ym)
results=[]
for name,X in features.items():
    for intercept in [False,True]:
        for alpha in np.logspace(-4,2,31):
            P=np.array([pred(X,good[good!=j],[j],alpha,intercept)[0] for j in good])
            err=np.mean((P-Y[good])**2,axis=0)**.5
            score=np.mean(err[:2]**2)
            results.append((score,name,intercept,alpha,err,P))
results.sort(key=lambda r:r[0])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for r in results[:16]:
    score,name,inter,alpha,err,_=r
    print(name,'intercept',inter,'ridge',alpha,'RMSE',err,
          'bad prediction',pred(features[name],good,bad,alpha,inter))
print('Best model by feature group')
for name in features:
    r=min((r for r in results if r[1]==name),key=lambda r:r[0])
    print(name,r[2],r[3],r[4])
best=results[0]
print('Best LOO vs true',np.c_[good,best[-1],Y[good]])
T=features['centerT']
u,s,v=np.linalg.svd(T,full_matrices=False)
print('Template singular values',s)
print('First template coordinates and true DC',np.c_[np.arange(12),u[:,:3]*s[:3],Y])
np.savez('/work/DC_features.npz',**features,Y=Y)
```

> **Reviewer note on this step (code): allowed.** Targets and predictors are both weights; no behavior is involved.

**Test harness** (ran the program)

~~~~text
centerT intercept True ridge 0.0001 RMSE [0.1541 0.1124 0.1894] bad prediction [[-0.0316  0.1385  0.0318]
 [-0.1805  0.035   0.1241]
 [ 0.3389  0.1575 -0.0017]]
centerT intercept True ridge 0.00015848931924611142 RMSE [0.1541 0.1124 0.1894] bad prediction [[-0.0317  0.1386  0.0319]
 [-0.1805  0.035   0.1241]
 [ 0.3389  0.1574 -0.0017]]
centerT intercept True ridge 0.00025118864315095795 RMSE [0.1541 0.1124 0.1894] bad prediction [[-0.0318  0.1387  0.032 ]
 [-0.1805  0.0352  0.1241]
 [ 0.3389  0.1573 -0.0017]]
centerT intercept True ridge 0.00039810717055349735 RMSE [0.1541 0.1125 0.1894] bad prediction [[-0.0319  0.1388  0.0321]
 [-0.1805  0.0354  0.1241]
 [ 0.3389  0.1572 -0.0016]]
centerT intercept True ridge 0.000630957344480193 RMSE [0.1541 0.1125 0.1893] bad prediction [[-0.032   0.1389  0.0324]
 [-0.1805  0.0356  0.1241]
 [ 0.3388  0.1569 -0.0015]]
centerT intercept True ridge 0.001 RMSE [0.1541 0.1126 0.1893] bad prediction [[-0.0323  0.1392  0.0328]
 [-0.1806  0.0361  0.124 ]
 [ 0.3388  0.1565 -0.0014]]
centerT intercept True ridge 0.001584893192461114 RMSE [0.154  0.1128 0.1892] bad prediction [[-0.0328  0.1396  0.0334]
 [-0.1807  0.0369  0.124 ]
 [ 0.3387  0.1558 -0.0011]]
centerT intercept True ridge 0.002511886431509582 RMSE [0.154 0.113 0.189] bad prediction [[-0.0334  0.1403  0.0343]
 [-0.1808  0.038   0.1239]
 [ 0.3386  0.1547 -0.0007]]
centerT intercept True ridge 0.003981071705534973 RMSE [0.154  0.1134 0.1887] bad prediction [[-0.0345  0.1413  0.0358]
 [-0.1809  0.0398  0.1237]
 [ 0.3384  0.1531 -0.    ]]
centerT intercept True ridge 0.00630957344480193 RMSE [0.1539 0.1141 0.1884] bad prediction [[-0.0361  0.1429  0.0379]
 [-0.1812  0.0427  0.1234]
 [ 0.3381  0.1505  0.001 ]]
centerT intercept True ridge 0.01 RMSE [0.1538 0.115  0.1878] bad prediction [[-0.0383  0.1452  0.041 ]
 [-0.1816  0.0471  0.1229]
 [ 0.3376  0.1465  0.0026]]
centerT intercept True ridge 0.01584893192461114 RMSE [0.1537 0.1165 0.1869] bad prediction [[-0.0415  0.1487  0.0453]
 [-0.1821  0.0539  0.1221]
 [ 0.3367  0.1403  0.0052]]
centerT intercept True ridge 0.025118864315095822 RMSE [0.1535 0.1188 0.1856] bad prediction [[-0.0457  0.1535  0.0508]
 [-0.1827  0.0642  0.1205]
 [ 0.3352  0.131   0.0092]]
centerT intercept True ridge 0.039810717055349734 RMSE [0.1533 0.1221 0.1838] bad prediction [[-0.0508  0.1602  0.0572]
 [-0.1833  0.0793  0.1177]
 [ 0.3329  0.1173  0.0155]]
centerT intercept True ridge 0.06309573444801936 RMSE [0.1532 0.1269 0.1816] bad prediction [[-0.0564  0.1688  0.0636]
 [-0.1837  0.1007  0.113 ]
 [ 0.3292  0.0977  0.0248]]
centerT intercept True ridge 0.1 RMSE [0.1531 0.1333 0.1788] bad prediction [[-0.062   0.1798  0.0688]
 [-0.1835  0.1298  0.1054]
 [ 0.3238  0.0709  0.0382]]
Best model by feature group
init_DC False 0.3981071705534973 [0.1329 0.2006 0.1373]
B True 0.0001 [0.209  0.3392 0.1516]
dB False 0.0001 [0.1785 0.2215 0.1316]
W3B True 0.0001 [0.1984 0.2079 0.1189]
T True 0.001584893192461114 [0.162  0.1296 0.1824]
centerT True
... [1756 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll compare several initialization-to-weight repair mechanisms: spectral amplification, cross-channel coupling, and stationary temporal filtering. Their scores will measure reconstruction of held-out intact weights only.

```python
# WHY: Select a temporal repair mechanism by predicting held-out healthy weight rows, not outputs or activations.
import numpy as np
from scipy.fft import dct,idct
from scipy.ndimage import shift
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
groups=[(1,2),(2,3),(3,4),(4,6),(6,10),(10,16),(16,24),(24,48)]
# Non-DC spectral predictions, each fitted only to the intact weight tensors.
def spectral(tr,alpha,cross,nonlinear,power):
    P=C0.copy()
    for h in range(2):
        for lo,hi in groups:
            X=C0[:,:,lo:hi].transpose(0,2,1)
            if not cross:X=X[:,:,[h]]
            if nonlinear:
                X=np.concatenate([X,np.tanh(X/.05)*.05],axis=2)
            X=X.reshape(12,hi-lo,-1)
            y=C[:,h,lo:hi]
            xx=X[tr].reshape(-1,X.shape[-1]);yy=y[tr].ravel()
            penalty=alpha*np.mean(np.sum(xx**2,axis=0))
            coef=np.linalg.solve(xx.T@xx+penalty*np.eye(xx.shape[1]),xx.T@yy)
            P[:,h,lo:hi]=X@coef
    if power:
        for h in range(2):
            target=np.mean(np.linalg.norm(C[tr,h,1:8],axis=1))
            norms=np.linalg.norm(P[:,h,1:8],axis=1)
            P[:,h,1:]*=(target/np.maximum(norms,.02))[:,None]**power
    return P
# Convolutional feature design with either symmetric or asymmetric lag responses.
A0=ini['W1'].reshape(12,2,48)
A0=A0-A0.mean(axis=2,keepdims=True)
def conv_features(width,sym,mode):
    fs=[]
    for c in range(2):
        for lag in (range(width+1) if sym else range(-width,width+1)):
            a=A0[:,c]
            if mode=='zero':
                def sh(l):
                    b=np.zeros_like(a)
                    if l>=0:b[:,l:]=a[:,:48-l]
                    else:b[:,:l]=a[:,-l:]
                    return b
            else:
                ap=np.pad(a,((0,0),(width,width)),mode=mode)
                def sh(l):return ap[:,width-l:width-l+48]
            v=sh(lag)
            if sym and lag:v=(v+sh(-lag))/2
            v-=v.mean(axis=1,keepdims=True)
            fs.append(v)
    return np.stack(fs,axis=-1)
weight=np.ones((2,48));weight[:,0]=0
weight[:,:4]=np.array([0,4,2,1])[None,:]
weight[:,4:10]=.5
weight[:,10:]=.15
results=[]
for cross in [False,True]:
 for nonlinear in [False,True]:
  for alpha in [.01,.1,1,3]:
   for power in [0,.5,1]:
    P=np.array([spectral(good[good!=j],alpha,cross,nonlinear,power)[j] for j in good])
    err=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
    name=('spectral',alpha,cross,nonlinear,power)
    results.append((err,name,P))
for width in [3,7,15,23,47]:
 for sym in [True,False]:
  for mode in ['zero','reflect']:
   F=conv_features(width,sym,mode)
   Fd=dct(F,axis=1,norm='ortho')
   for alpha in [.01,.1,1,10,100]:
    preds=np.zeros_like(C)
    for j in good:
      tr=good[good!=j]
      for h in range(2):
        sw=np.sqrt(weight[h])
        xx=(Fd[tr]*sw[None,:,None]).reshape(-1,F.shape[-1])
        yy=(C[tr,h]*sw).ravel()
        ridge=alpha*np.trace(xx.T@xx)/xx.shape[1]
        coef=np.linalg.solve(xx.T@xx+ridge*np.eye(xx.shape[1]),xx.T@yy)
        preds[j,h]=Fd[j]@coef
    err=np.mean(np.sum((preds[good]-C[good])**2*weight,axis=(1,2)))
    results.append((err,('conv',width,sym,mode,alpha),preds[good]))
results.sort(key=lambda a:a[0])
print('Best non-DC weight reconstruction scores')
for err,name,p in results[:25]:
 print(round(err,6),name,'first-three-mode RMSE',np.sqrt(np.mean((p[:,:,1:4]-C[good,:,1:4])**2,axis=(0,2))))
np.savez('/work/temporal_cv.npz',scores=np.array([r[0] for r in results]),
         names=np.array([str(r[1]) for r in results]),preds=np.array([r[2] for r in results]))
# Save reusable helper definitions without any network-evaluation code.
import inspect
with open('/work/temporal_helpers.py','w') as f:
 f.write("import numpy as np\nfrom scipy.fft import dct,idct\n")
 f.write("z=np.load('/work/source.npz');ini=np.load('/work/init.npz')\n")
 f.write("good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')\n")
 f.write("C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')\n")
 f.write("C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')\n")
 f.write("groups="+repr(groups)+"\n")
 f.write(inspect.getsource(spectral))
 f.write("A0=ini['W1'].reshape(12,2,48);A0=A0-A0.mean(axis=2,keepdims=True)\n")
 f.write(inspect.getsource(conv_features))
 f.write("weight=np.ones((2,48));weight[:,0]=0;weight[:,:4]=np.array([0,4,2,1])[None,:];weight[:,4:10]=.5;weight[:,10:]=.15\n")
```

> **Reviewer note on this step (code): allowed.** This is a weight-to-weight regression validated on intact rows.

**Test harness** (ran the program)

~~~~text
Best non-DC weight reconstruction scores
0.725528 ('spectral', 1, False, True, 0.5) first-three-mode RMSE [0.19177001 0.19631452]
0.73341 ('spectral', 0.1, False, True, 0.5) first-three-mode RMSE [0.19365248 0.19882857]
0.734475 ('spectral', 0.1, False, False, 0.5) first-three-mode RMSE [0.18967653 0.20049952]
0.738177 ('spectral', 1, False, False, 0.5) first-three-mode RMSE [0.19361178 0.19738523]
0.743818 ('spectral', 0.01, False, False, 0.5) first-three-mode RMSE [0.19141845 0.20182669]
0.748722 ('spectral', 0.1, False, True, 0) first-three-mode RMSE [0.18947347 0.20462561]
0.757085 ('spectral', 0.1, False, False, 0) first-three-mode RMSE [0.18857396 0.20550839]
0.762052 ('spectral', 3, False, True, 0.5) first-three-mode RMSE [0.2019498 0.196817 ]
0.770172 ('spectral', 0.01, False, False, 0) first-three-mode RMSE [0.19016211 0.20697051]
0.782365 ('spectral', 1, False, True, 0) first-three-mode RMSE [0.20183661 0.20364332]
0.815277 ('spectral', 0.1, False, True, 1) first-three-mode RMSE [0.21447381 0.20358273]
0.819491 ('spectral', 3, False, False, 0.5) first-three-mode RMSE [0.21437979 0.20116602]
0.8224 ('spectral', 0.1, True, False, 0) first-three-mode RMSE [0.19488107 0.21988665]
0.827014 ('spectral', 1, False, True, 1) first-three-mode RMSE [0.21429132 0.20537185]
0.827052 ('spectral', 0.01, False, False, 1) first-three-mode RMSE [0.21288942 0.20491745]
0.827052 ('spectral', 0.1, False, False, 1) first-three-mode RMSE [0.21288942 0.20491745]
0.827052 ('spectral', 1, False, False, 1) first-three-mode RMSE [0.21288942 0.20491745]
0.827052 ('spectral', 3, False, False, 1) first-three-mode RMSE [0.21288942 0.20491745]
0.829137 ('spectral', 3, False, True, 1) first-three-mode RMSE [0.21430159 0.20580663]
0.829657 ('spectral', 0.1, True, False, 0.5) first-three-mode RMSE [0.20361284 0.21384473]
0.839411 ('spectral', 1, True, True, 0.5) first-three-mode RMSE [0.2113133  0.20835936]
0.844975 ('conv', 7, True, 'reflect', 1) first-three-mode RMSE [0.21006115 0.21412285]
0.846573 ('spectral', 0.01, True, False, 0.5) first-three-mode RMSE [0.20643493 0.2164926 ]
0.846917 ('spectral', 1, False, False, 0) first-three-mode RMSE [0.21665882 0.20796573]
0.851238 ('spectral', 1, True, False, 0.5) first-three-mode RMSE [0.21748806 0.20583375]

[passes left 50 of 50; replies left 79 of 90; tool time used 193 s of 3600 s]
~~~~

### Step 12: Astra

The replacements may also contain useful evidence about the shared learning dynamics. I’ll check whether their initialization fingerprints match nearby training seeds; this uses only comparisons with their stored weights.

```python
# WHY: Search for donor initialization fingerprints to obtain additional weight-to-weight reconstruction evidence.
import numpy as np,time
from scipy.fft import dct,idct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
bad=np.load('/work/bad.npy');good=np.load('/work/good.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
# A fingerprint score that discounts learned low-frequency components.
gain=np.ones((2,48));gain[0]=.9;gain[1]=.45
precision=np.ones((2,48));precision[0]=1/.055**2;precision[1]=1/.065**2
precision[:,:8]=0
F=idct(C[bad]*gain*precision,axis=-1,norm='ortho').reshape(3,96)
penalty=(gain**2*precision).reshape(-1)
seed0=2086815890
seeds=np.unique(np.r_[np.arange(seed0-10000,seed0+10001,dtype=np.int64),
                       seed0+np.array([-100000,-50000,-12345,-1234,-777,777,1234,12345,50000,100000])])
t=time.time();top=[];best=np.full(3,-np.inf);bestinfo=[None]*3
for seed in seeds:
    raw=np.random.RandomState(int(seed)).randint(0,2**32,size=1152,dtype=np.uint32)
    A=((raw&0xffffff).astype(float)/2**23-1).reshape(12,96)*np.float32(1/np.sqrt(96))
    # The diagonal penalty is nearly constant for random initialization; exact DCT penalty retained.
    Q=dct(A.reshape(12,2,48),axis=-1,norm='ortho')
    scores=A@F.T-.5*np.sum(Q**2*gain**2*precision,axis=(1,2))[:,None]
    ix=np.argmax(scores,axis=0);sc=scores[ix,np.arange(3)]
    joint=float(sc.sum())
    if len(top)<20 or joint>top[-1][0]:
        top.append((joint,int(seed),ix.tolist(),sc.tolist()))
        top.sort(reverse=True);top=top[:20]
    for k in range(3):
        if sc[k]>best[k]:
            best[k]=sc[k];bestinfo[k]=(int(seed),int(ix[k]))
print('Search seconds',time.time()-t)
print('Best joint seeds:',top[:12])
print('Best individual fingerprints:',bestinfo,best)
# Reference scores for source-initialization fingerprints of known healthy rows.
Q0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
ref=np.sum(C[good]*Q0[good]*gain*precision-.5*Q0[good]**2*gain**2*precision,axis=(1,2))
print('Healthy true-source reference scores',np.c_[good,ref])
np.savez('/work/donor_search.npz',best=np.array(bestinfo),scores=best,
         jointseeds=np.array([v[1] for v in top]),jointscore=np.array([v[0] for v in top]))
```

> **Reviewer note on this step (code): allowed.** It searches for a donor initialization fingerprint using weights only.

**Test harness** (ran the program)

~~~~text
Search seconds 5.593894004821777
Best joint seeds: [(26.39474654786552, 2086809150, [2, 1, 8], [10.327553349560358, 10.12218652147326, 5.945006676831902]), (24.23119559718486, 2086821682, [8, 8, 10], [-5.1698787551573275, 20.549165479332498, 8.851908873009691]), (23.438332613825118, 2086813101, [7, 7, 8], [14.07591058890431, 12.304125851379599, -2.9417038264587916]), (23.173063630272196, 2086807851, [1, 1, 9], [9.542289725360757, 15.083964843821576, -1.4531909389101365]), (23.112734199056717, 2086818142, [5, 5, 5], [11.281335437181635, 3.7541608725196802, 8.077237889355402]), (22.996322191817534, 2086818599, [0, 5, 5], [15.9673241865721, 12.934695654375439, -5.905697649130007]), (22.793999542479842, 2086823196, [8, 5, 2], [9.840310075530507, 18.28309759863162, -5.329408131682285]), (22.77722452155678, 2086823622, [0, 3, 0], [25.733821229955453, 2.317890239724999, -5.274486948123673]), (21.923642430874253, 2086811425, [2, 1, 2], [13.683589022140133, 8.995369425201751, -0.7553160164676314]), (20.78421855477589, 2086819840, [4, 0, 1], [1.0397685532856755, 20.147768464501034, -0.40331846301081953]), (20.763660104298243, 2086818644, [1, 1, 9], [5.735539614732506, 18.082667296453934, -3.0545468068881974]), (20.53960508998394, 2086814640, [0, 0, 5], [6.437093175764787, 22.25840952547677, -8.155897611257618])]
Best individual fingerprints: [(2086823622, 0), (2086823143, 10), (2086814148, 3)] [25.73382123 27.23107839 12.80596174]
Healthy true-source reference scores [[ 0.         21.99609579]
 [ 1.          5.26529889]
 [ 2.         27.81643214]
 [ 4.         16.85943246]
 [ 5.         36.14028052]
 [ 6.         22.16200665]
 [ 7.         15.22297903]
 [ 9.         19.03564976]
 [10.         34.28194005]]

[passes left 50 of 50; replies left 78 of 90; tool time used 200 s of 3600 s]
~~~~

### Step 13: Astra

The donor-seed check was inconclusive. Next I’ll test whether changes in the outgoing weights explain rotations between the original bottleneck filters, which could improve reconstruction beyond independent spectral scaling.

```python
# WHY: Test cross-layer alignment corrections against intact incoming weights only.
exec(open('/work/temporal_helpers.py').read())
B=z['W2'];B0=ini['W2'];D=B-B0
original=C0.copy()
rawmaps={
 'B_T_B0':B.T@B0,
 'B0_T_B':B0.T@B,
 'B_T_B':B.T@B,
 'dB_T_dB':D.T@D,
 'deltaGram':B.T@B-B0.T@B0,
 'BpinvB0':np.linalg.pinv(B)@B0,
 'B0pinvB':np.linalg.pinv(B0)@B,
 'dB_T_B0':D.T@B0,
 'B0_T_dB':B0.T@D,
}
results=[]
for name,R in rawmaps.items():
    R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
    R=R-np.diag(np.diag(R))
    R=R/max(np.sqrt(np.mean(R**2)),1e-10)*.1
    for strength in [-4,-2,-1,-.5,0,.5,1,2,4]:
        C0=np.einsum('jk,kcf->jcf',np.eye(12)+strength*R,original)
        for alpha in [.1,1]:
            for power in [0,.5]:
                P=np.array([spectral(good[good!=j],alpha,False,False,power)[j] for j in good])
                err=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
                results.append((err,name,strength,alpha,power,P))
results.sort(key=lambda x:x[0])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Best cross-layer rotation models')
for r in results[:20]:print(r[:5])
for name in rawmaps:
    r=min((r for r in results if r[1]==name),key=lambda x:x[0])
    print('Best',r[:5])
best=results[0]
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((best[-1][:,:,:4]-C[good,:,:4])[:,:,1:]**2,axis=(1,2)))])
np.savez('/work/rotation_cv.npz',scores=np.array([r[0] for r in results]),names=np.array([str(r[1:5]) for r in results]),preds=np.array([r[-1] for r in results]))
```

> **Reviewer note on this step (code): allowed.** Weight-only alignment is scored on held-out weights.

**Test harness** (ran the program)

~~~~text
Best cross-layer rotation models
(np.float64(0.6831196169077163), 'BpinvB0', 1, 0.1, 0.5)
(np.float64(0.6860241729805704), 'BpinvB0', 0.5, 0.1, 0.5)
(np.float64(0.6907856620459055), 'BpinvB0', 1, 1, 0.5)
(np.float64(0.6934233363330364), 'BpinvB0', 0.5, 1, 0.5)
(np.float64(0.704474410187468), 'B_T_B0', 0.5, 0.1, 0.5)
(np.float64(0.7095749333156794), 'B_T_B0', 0.5, 1, 0.5)
(np.float64(0.7139427296181269), 'dB_T_B0', 0.5, 0.1, 0.5)
(np.float64(0.7151077294010947), 'B0pinvB', -0.5, 0.1, 0.5)
(np.float64(0.7160380026598682), 'B_T_B0', 1, 0.1, 0.5)
(np.float64(0.7161667856490985), 'B_T_B0', 1, 1, 0.5)
(np.float64(0.7191931687810644), 'B_T_B0', 1, 0.1, 0)
(np.float64(0.7194700440725933), 'B0pinvB', -0.5, 1, 0.5)
(np.float64(0.7208769795628674), 'dB_T_B0', 0.5, 1, 0.5)
(np.float64(0.7213722789840642), 'dB_T_B0', 1, 0.1, 0.5)
(np.float64(0.7224001546491072), 'B0pinvB', -1, 0.1, 0.5)
(np.float64(0.723605434801018), 'B_T_B0', 0.5, 0.1, 0)
(np.float64(0.7247062007071611), 'B0pinvB', -1, 1, 0.5)
(np.float64(0.7251399620239377), 'BpinvB0', 1, 0.1, 0)
(np.float64(0.7265213705641628), 'dB_T_B0', 1, 1, 0.5)
(np.float64(0.731800153077452), 'B0_T_dB', -0.5, 0.1, 0.5)
Best (np.float64(0.704474410187468), 'B_T_B0', 0.5, 0.1, 0.5)
Best (np.float64(0.7344749467433042), 'B0_T_B', 0, 0.1, 0.5)
Best (np.float64(0.7344749467433042), 'B_T_B', 0, 0.1, 0.5)
Best (np.float64(0.7344749467433042), 'dB_T_dB', 0, 0.1, 0.5)
Best (np.float64(0.7344749467433042), 'deltaGram', 0, 0.1, 0.5)
Best (np.float64(0.6831196169077163), 'BpinvB0', 1, 0.1, 0.5)
Best (np.float64(0.7151077294010947), 'B0pinvB', -0.5, 0.1, 0.5)
Best (np.float64(0.7139427296181269), 'dB_T_B0', 0.5, 0.1, 0.5)
Best (np.float64(0.731800153077452), 'B0_T_dB', -0.5, 0.1, 0.5)
Best per-row low-mode RMSE [[ 0.      0.138 ]
 [ 1.      0.1295]
 [ 2.      0.141 ]
 [ 4.      0.2816]
 [ 5.      0.1262]
 [ 6.      0.1325]
 [ 7.      0.2476]
 [ 9.      0.2175]
 [10.      0.1522]]

[passes left 50 of 50; replies left 77 of 90; tool time used 203 s of 3600 s]
~~~~

### Step 14: Astra

I’ll refine the mean and bias repairs using combinations of initialization fingerprints and downstream weight products. I’ll retain an ensemble of predictors that reconstruct intact weights well, rather than relying on one fragile estimate.

```python
# WHY: Estimate missing DC coefficients and biases solely from algebraic weight features, validated on intact weight entries.
import numpy as np
from scipy.fft import dct
from scipy.special import expit
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];D=B-B0
def soft(a,t):return np.sign(a)*np.maximum(np.abs(a)-t,0)
V4s={'final':z['W4'],'delta':z['W4']-ini['W4'],
     'positive':np.maximum(z['W4'],0),'soft':soft(z['W4'],.06)}
V3s={'final':z['W3'],'delta':z['W3']-ini['W3'],
     'positive':np.maximum(z['W3'],0),'negative':np.minimum(z['W3'],0),
     'soft':soft(z['W3'],.07)}
features={}
for n4,V4 in V4s.items():
    V4=V4-V4.mean(axis=0)
    for n3,V3 in V3s.items():
        for n2,V2 in [('final',B),('delta',D)]:
            features[n4+'/'+n3+'/'+n2]=(V4@V3@V2).T
features['B']=B.T;features['dB']=D.T
features['W3B']=(z['W3']@B).T
db=z['b2']-ini['b2']
stats=np.c_[B.T@z['b2'],D.T@db,
            B.mean(axis=0),D.mean(axis=0),np.linalg.norm(B,axis=0),
            np.linalg.norm(D,axis=0),np.mean(np.sign(D)*np.sign(db[:,None]),axis=0),
            np.linalg.norm(np.maximum(B,0),axis=0),np.linalg.norm(np.minimum(B,0),axis=0)]
features['stats']=(stats-stats.mean(axis=0))/stats.std(axis=0)
features['biasproj']=np.c_[B.T@z['b2'],D.T@db]
init=np.c_[C0[:,:,0],ini['b1']]
def kernel(X):
    X=X-X.mean(axis=0)
    K=X@X.T
    return K/(np.trace(K)/12)
KI=kernel(init)
KN=kernel(np.c_[init,np.tanh(init/.04)*.04])
KS=kernel(features['stats'])
# Keep the model search entirely in weight space.
records=[]
for name,F in features.items():
    K0=kernel(F)
    for iname,IK in [('none',0*KI),('linear',KI),('saturating',KN),('stats',KS)]:
        blends=[0] if iname=='none' else [.1,.3,1,3,10]
        for blend in blends:
            K=K0+blend*IK
            K=K/(np.trace(K)/12)
            for alpha in np.logspace(-3,1,13):
                # Generalized least squares with an unpenalized intercept.
                P=np.zeros((len(good),3))
                for h,j in enumerate(good):
                    tr=good[good!=j]
                    A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
                    ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
                    mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                    coeff=ai[:,1:]-ai[:,[0]]*mean
                    P[h]=mean+K[j,tr]@coeff
                mse=np.mean((P-Y[good])**2,axis=0)
                A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
                ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
                mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                coeff=ai[:,1:]-ai[:,[0]]*mean
                pred=mean+K[np.ix_(bad,good)]@coeff
                records.append((name,iname,blend,alpha,mse,P,pred))
mse=np.array([r[4] for r in records]);pred=np.array([r[6] for r in records]);loo=np.array([r[5] for r in records])
names=np.array([str(r[:4]) for r in records])
np.savez('/work/dc_models.npz',mse=mse,pred=pred,loo=loo,names=names)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for out in range(3):
    order=np.argsort(mse[:,out])
    print('\nOUTPUT',out,'best weight-only models')
    shown=set()
    for ix in order:
        r=records[ix]
        key=r[:3]
        if key in shown:continue
        shown.add(key)
        print(r[:4],'RMSE',mse[ix,out]**.5,'repair',pred[ix,:,out])
        if len(shown)==10:break
    ix=order[0]
    print('Best held-out predictions vs healthy entries',np.c_[good,loo[ix,:,out],Y[good,out]])
    selected=order[:100]
    print('Top100 repair mean, SD',pred[selected,:,out].mean(axis=0),pred[selected,:,out].std(axis=0))
```

> **Reviewer note on this step (code): allowed.** This is a weight-feature regression onto weights.

**Test harness** (ran the program)

~~~~text

OUTPUT 0 best weight-only models
('biasproj', 'linear', 1, np.float64(0.001)) RMSE 0.12850477507489502 repair [-0.1976 -0.4605  0.3827]
('biasproj', 'linear', 3, np.float64(0.001)) RMSE 0.1286167709643892 repair [-0.1989 -0.4602  0.3834]
('biasproj', 'linear', 0.3, np.float64(0.001)) RMSE 0.1291971070997688 repair [-0.1963 -0.4597  0.3813]
('biasproj', 'linear', 10, np.float64(0.001)) RMSE 0.12982553249378231 repair [-0.2025 -0.4583  0.3849]
('biasproj', 'linear', 0.1, np.float64(0.001)) RMSE 0.1313751887196248 repair [-0.1937 -0.4569  0.3777]
('soft/final/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.1348778274679865 repair [-0.0381 -0.26    0.3566]
('soft/final/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.1360015663906963 repair [-0.0396 -0.257   0.357 ]
('soft/final/final', 'saturating', 0.3, np.float64(0.001)) RMSE 0.13674455880407438 repair [-0.0625 -0.2809  0.3772]
('delta/final/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.13713956423856893 repair [-0.0449 -0.2476  0.3654]
('delta/final/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.13795670656977585 repair [-0.046  -0.2453  0.3656]
Best held-out predictions vs healthy entries [[ 0.     -0.2113 -0.1259]
 [ 1.     -0.1035 -0.1032]
 [ 2.     -0.1407 -0.0651]
 [ 4.      0.126   0.4523]
 [ 5.     -0.0945 -0.1079]
 [ 6.     -0.0279 -0.1331]
 [ 7.      0.0752 -0.0328]
 [ 9.     -0.2372 -0.1932]
 [10.      0.0413 -0.0242]]
Top100 repair mean, SD [-0.0849 -0.3054  0.3679] [0.061  0.0719 0.031 ]

OUTPUT 1 best weight-only models
('soft/delta/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.09862977006169238 repair [0.109  0.0941 0.0969]
('soft/delta/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.10010522072366874 repair [0.1074 0.096  0.0963]
('delta/delta/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.10210081221638158 repair [0.1298 0.096  0.1274]
('delta/delta/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.10464550020305757 repair [0.1275 0.097  0.1278]
('soft/final/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.10618949954328016 repair [0.1327 0.0895 0.1249]
('delta/final/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.10729609034663581 repair [0.1602 0.091  0.161 ]
('soft/final/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.10840311901538503 repair [0.1314 0.0912 0.1249]
('delta/final/final', 'linear', 0.1, np.float64(0.001)) RMSE 0.11064142779973556 repair [0.1588 0.092  0.162 ]
('final/final/final', 'none', 0, np.float64(0.001)) RMSE 0.1126620531162583 repair [0.1394 0.0364 0.1562]
('final/final/final', 'saturating', 0.1, np.float64(0.001)) RMSE 0.11383716521671566 repair [0.1414 0.1228 0.1683]
Best held-out predictions vs healthy entries [[ 0.      0.5286  0.4871]
 [ 1.      0.5746  0.6913]
 [ 2.      0.0897  0.11  ]
 [ 4.     -0.4114 -0.3871]
 [ 5.      0.3041  0.3951]
 [ 6.      0.5431  0.6372]
 [ 7.      0.2269  0.033 ]
 [ 9.      0.5504  0.4562]
 [10.     -0.0852 -0.1723]]
Top100 repair mean, SD [0.1297 0.1241 0.1194] [0.0157 0.0452 0.0311
... [1697 more characters in messages.jsonl]
~~~~

### Step 15: Astra

I’ll examine bias-balancing directions and pairwise weight geometry. These provide additional weight-only checks on the reconstructed mean components, particularly the negative-heart-rate and positive-heart-rate filters.

```python
# WHY: Analyze cross-layer bias directions and pairwise Gram relationships as weight-only reconstruction constraints.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
B=z['W2'];B0=ini['W2'];D=B-B0
Y=np.c_[C[:,:,0],z['b1']]
dirs={}
for name,M,v in [('B',B,z['b2']),('dB',D,z['b2']-ini['b2']),
                 ('W3B',z['W3']@B,z['b3']),
                 ('W4W3B',z['W4']@z['W3']@B,z['b4'])]:
    for ridge in [0,.1,1,10]:
        dirs[name+str(ridge)]=-np.linalg.solve(M.T@M+ridge*np.eye(12),M.T@v)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print('DCs, bias, bias-balancing directions')
print(np.c_[np.arange(12),Y,dirs['B0'],dirs['dB0']])
print('Fit bias-balancing directions to incoming DC and bias weights')
for name,p in dirs.items():
    X=np.c_[np.ones(12),Y]
    coef=np.linalg.lstsq(X[good],p[good],rcond=None)[0]
    err=np.sqrt(np.mean((X[good]@coef-p[good])**2))
    print(name,'coef',coef,'relative error',err/np.std(p[good]))
# Offdiagonal Gram relationships between intact rows.
outs={'B':B,'dB':D,'B0':B0,'W3B':z['W3']@B,
      'T':(z['W4']-z['W4'].mean(axis=0))@z['W3']@B,
      'posT':(z['W4']-z['W4'].mean(axis=0))@np.maximum(z['W3'],0)@B}
pairs=np.array([(j,k) for j in good for k in good if j<k])
for dc in [0,1,4,16]:
    v=np.ones((2,48));v[:,0]=dc;v[:,1:4]=2;v[:,8:]=.2
    X=(C*np.sqrt(v)).reshape(12,-1)
    G=X@X.T
    g=G[pairs[:,0],pairs[:,1]]
    print('Gram DC weight',dc)
    for name,F in outs.items():
        K=F.T@F
        k=K[pairs[:,0],pairs[:,1]]
        print(name,round(np.corrcoef(g,k)[0,1],4),end='; ')
    print()
np.savez('/work/bias_directions.npz',**dirs)
```

> **Reviewer note on this step (code): allowed.** Only weight and bias tensors are used; no input vector.

**Test harness** (ran the program)

~~~~text
DCs, bias, bias-balancing directions
[[ 0.     -0.1259  0.4871 -0.2086  0.2439  0.0537]
 [ 1.     -0.1032  0.6913 -0.1251  0.2879 -0.1022]
 [ 2.     -0.0651  0.11    0.0427  0.1655  0.3469]
 [ 3.     -0.0157  0.0617 -0.0291  0.1997  0.0227]
 [ 4.      0.4523 -0.3871  0.1972  0.174  -0.3348]
 [ 5.     -0.1079  0.3951  0.0965  0.0928 -0.2978]
 [ 6.     -0.1331  0.6372 -0.0988  0.294   0.2421]
 [ 7.     -0.0328  0.033   0.0939  0.1264 -0.0199]
 [ 8.      0.132  -0.0348  0.1727 -0.0132 -0.132 ]
 [ 9.     -0.1932  0.4562  0.0502  0.2415 -0.0611]
 [10.     -0.0242 -0.1723  0.3611  0.106  -0.1029]
 [11.      0.3104 -0.0367  0.1306  0.268  -0.1415]]
Fit bias-balancing directions to incoming DC and bias weights
B0 coef [ 0.1681  0.2041  0.1579 -0.166 ] relative error 0.5710506337505739
B0.1 coef [ 0.1655  0.1977  0.154  -0.1694] relative error 0.5669266444510069
B1 coef [ 0.1459  0.1521  0.1261 -0.1914] relative error 0.5373268409519456
B10 coef [ 0.0689  0.0343  0.0473 -0.1865] relative error 0.465586384196882
dB0 coef [ 0.1779 -1.2136 -0.7784 -1.2935] relative error 0.7034478815330604
dB0.1 coef [ 0.1661 -1.1442 -0.7289 -1.2253] relative error 0.6988909639083084
dB1 coef [ 0.1044 -0.7637 -0.4656 -0.8533] relative error 0.6679664620993524
dB10 coef [ 0.0207 -0.1804 -0.0966 -0.2377] relative error 0.5934354954085131
W3B0 coef [ 0.0255  0.0175 -0.0373 -0.0578] relative error 0.7675481727019597
W3B0.1 coef [ 0.0255  0.0173 -0.0373 -0.0578] relative error 0.7678622397916186
W3B1 coef [ 0.0251  0.0159 -0.0375 -0.0579] relative error 0.7706149149226943
W3B10 coef [ 0.022   0.0063 -0.0376 -0.0575] relative error 0.7925079621921279
W4W3B0 coef [ 0.0084 -0.0326 -0.0298 -0.0319] relative error 0.8522633101729852
W4W3B0.1 coef [ 0.0084 -0.0325 -0.0298 -0.0318] relative error 0.8524721692273043
W4W3B1 coef [ 0.0082 -0.0313 -0.0289 -0.0311] relative error 0.8542944652027306
W4W3B10 coef [ 0.0066 -0.0229 -0.023  -0.0256] relative error 0.868045831763622
Gram DC weight 0
B 0.0712; dB 0.1208; B0 0.0575; W3B -0.2428; T -0.1854; posT -0.0691; 
Gram DC weight 1
B 0.2892; dB 0.3908; B0 0.1236; W3B 0.2948; T 0.3941; posT 0.1567; 
Gram DC weight 4
B 0.3649; dB 0.4652; B0 0.1252; W3B 0.7317; T 0.8193; posT 0.3206; 
Gram DC weight 16
B 0.3346; dB 0.4182; B0 0.1056; W3B 0.7775; T 0.8466; posT 0.3304; 

[passes left 50 of 50; replies left 75 of 90; tool time used 213 s of 3600 s]
~~~~

### Step 16: Astra

I’ll test regularized backward weight alignment as well. Unlike raw forward weight products, this compensates for unequal scales in the downstream layers and may better recover the missing filters’ mean components.

```python
# WHY: Compare regularized inverses of weight tensors as predictors of missing incoming-weight DC terms and biases.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];V3=z['W3'];V4=z['W4']-z['W4'].mean(axis=0)
u3,s3,v3=np.linalg.svd(V3,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
def kernel(F):
    F=F-F.mean(axis=0)
    K=F@F.T
    return K/(np.trace(K)/12)
init=np.c_[C0[:,:,0],ini['b1']]
KI=kernel(np.c_[init,np.tanh(init/.04)*.04])
records=[]
for a3 in [.001,.01,.1,1,10,100,10000]:
    F3=(v3.T*(s3/(s3*s3+a3)))@(u3.T@V4.T)
    for ab in [.001,.1,1,10,100,10000]:
        F=(vb.T*(sb/(sb*sb+ab)))@(ub.T@F3)
        K0=kernel(F)
        for blend in [0,.03,.1,.3,1]:
            K=(K0+blend*KI)/(1+blend)
            for alpha in [.001,.01,.1,1]:
                P=[]
                for j in good:
                    tr=good[good!=j]
                    A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
                    ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
                    mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                    coeff=ai[:,1:]-ai[:,[0]]*mean
                    P.append(mean+K[j,tr]@coeff)
                P=np.array(P)
                mse=np.mean((P-Y[good])**2,axis=0)
                A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
                ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
                mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
                coeff=ai[:,1:]-ai[:,[0]]*mean
                pred=mean+K[np.ix_(bad,good)]@coeff
                records.append(((a3,ab,blend,alpha),mse,P,pred,F))
mse=np.array([r[1] for r in records]);loo=np.array([r[2] for r in records]);pred=np.array([r[3] for r in records])
np.savez('/work/dual_dc_models.npz',mse=mse,loo=loo,pred=pred,names=np.array([str(r[0]) for r in records]))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for out in range(3):
    order=np.argsort(mse[:,out])
    print('OUTPUT',out)
    for ix in order[:10]:print(records[ix][0],mse[ix,out]**.5,pred[ix,:,out])
    ix=order[0]
    print('LOO',np.c_[good,loo[ix,:,out],Y[good,out]])
```

> **Reviewer note on this step (code): allowed.** Regularized inverses of weight matrices are used as features.

**Test harness** (ran the program)

~~~~text
OUTPUT 0
(100, 10, 0, 0.001) 0.11638010720061615 [-0.0965 -0.1925  0.3442]
(100, 10, 0, 0.01) 0.11755385939461753 [-0.0954 -0.1903  0.3426]
(10000, 10, 0, 0.001) 0.12010514443403111 [-0.086  -0.1786  0.3285]
(10000, 10, 0, 0.01) 0.12190730365420055 [-0.0854 -0.1759  0.3262]
(10000, 1, 0, 0.001) 0.12252416703435594 [-0.1028 -0.1768  0.2868]
(10000, 1, 0, 0.01) 0.12386499410754023 [-0.0988 -0.17    0.2856]
(10000, 0.1, 0, 0.001) 0.1239770405397876 [-0.1038 -0.1758  0.2779]
(100, 1, 0, 0.001) 0.1239927721779814 [-0.1075 -0.1896  0.3038]
(10000, 0.001, 0, 0.001) 0.12415523797906818 [-0.1039 -0.1757  0.2768]
(100, 1, 0, 0.01) 0.12476161625590182 [-0.1046 -0.1843  0.3033]
LOO [[ 0.     -0.1621 -0.1259]
 [ 1.     -0.1205 -0.1032]
 [ 2.     -0.0483 -0.0651]
 [ 4.      0.1283  0.4523]
 [ 5.     -0.0246 -0.1079]
 [ 6.     -0.1456 -0.1331]
 [ 7.     -0.023  -0.0328]
 [ 9.     -0.243  -0.1932]
 [10.      0.0492 -0.0242]]
OUTPUT 1
(10000, 10000, 0.03, 0.001) 0.10537160626362008 [0.1409 0.0935 0.1571]
(10000, 10000, 0.03, 0.01) 0.10791218982044995 [0.1428 0.1031 0.1463]
(10000, 10000, 0, 0.001) 0.11281657943720821 [0.1408 0.0361 0.1554]
(10000, 100, 0.03, 0.001) 0.11347123659485527 [0.14   0.0803 0.1512]
(10000, 10000, 0.1, 0.001) 0.11400769286169432 [0.1422 0.1225 0.1679]
(10000, 10000, 0.1, 0.01) 0.11491617258009171 [0.1411 0.1323 0.1571]
(10000, 10000, 0, 0.01) 0.11560282847674663 [0.1478 0.0493 0.1434]
(10000, 100, 0.03, 0.01) 0.11578781490834292 [0.1416 0.0906 0.1394]
(10000, 100, 0, 0.001) 0.11832176275394074 [0.1422 0.0283 0.1447]
(100, 10000, 0.03, 0.001) 0.11933723457713778 [0.2107 0.0805 0.1112]
LOO [[ 0.      0.5131  0.4871]
 [ 1.      0.6009  0.6913]
 [ 2.      0.1316  0.11  ]
 [ 4.     -0.4471 -0.3871]
 [ 5.      0.2892  0.3951]
 [ 6.      0.5468  0.6372]
 [ 7.      0.2649  0.033 ]
 [ 9.      0.5201  0.4562]
 [10.     -0.0736 -0.1723]]
OUTPUT 2
(0.001, 0.001, 1, 0.001) 0.12652852349450394 [0.2063 0.1092 0.1021]
(0.001, 0.1, 1, 0.001) 0.1266510071160408 [0.2058 0.1088 0.101 ]
(0.001, 0.001, 1, 0.01) 0.12701744472489065 [0.2017 0.1073 0.1022]
(0.001, 0.1, 1, 0.01) 0.12713784447623808 [0.2011 0.107  0.101 ]
(0.001, 1, 1, 0.001) 0.1276397926622703 [0.2013 0.1063 0.0918]
(0.001, 1, 1, 0.01) 0.12810685847075637 [0.1968 0.1045 0.0921]
(0.001, 10000, 1, 0.001) 0.12983029806221696 [0.1416 0.1158 0.0139]
(0.001, 10000, 1, 0.01) 0.130243202897118 [0.1385 0.1144 0.016 ]
(0.001, 100, 1, 0.001) 0.13070053473989868 [0.1495 0.112  0.0198]
(0.001, 0.001, 1, 0.1) 0.13078190261578762 [0.165  0.0938 0.1022]
LOO [[ 0.     -0.0928 -0.2086]
 [ 1.     -0.1322 -0.1251]
 [ 2.      0.1115  0.0427]
 [ 4.      0.252   0.1972]
 [ 5.      0.0027  0.0965]
 [ 6.      0.0463 -0.0988]
 [ 7.     -0.0468  0.0939]
 [ 9.     -0.0579  0.0502]
 [10.      0.113   0.3611]]

[passes left 50 of 50; replies left 74 of 90; tool time used 215 s of 3600 s]
~~~~

### Step 17: Astra

I’ll test a shared symmetric spectral operator next. This can recover couplings between temporal frequencies while remaining constrained by the original initialization and the nine intact weight rows.

```python
# WHY: Test symmetric, regularized initialization-to-trained-weight operators using only held-out weight reconstruction error.
exec(open('/work/temporal_helpers.py').read())
from scipy.linalg import eigh
original=C0.copy()
B=z['W2'];B0=ini['W2']
R=np.linalg.pinv(B)@B0
R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1
def sym_predict(tr, modes, joint, reg, psd, mix):
    X0=np.einsum('jk,kcf->jcf',np.eye(12)+mix*R,original)
    # Baseline trained exclusively on the selected intact rows.
    global C0
    C0=X0
    P=spectral(tr,.1,False,False,.5)
    groupch=[(0,1)] if joint else [(0,),(1,)]
    for ch in groupch:
        X=X0[:,ch,1:modes+1].reshape(12,-1)
        Y=C[:,ch,1:modes+1].reshape(12,-1)
        # Diagonal prior estimated from intact weights.
        gain=(X[tr]*Y[tr]).sum(axis=0)/(np.sum(X[tr]**2,axis=0)+.003)
        K0=np.diag(gain)
        F=X[tr].T@X[tr]
        eig,U=eigh(F)
        lam=reg*np.trace(F)/F.shape[0]
        H=X[tr].T@Y[tr]+Y[tr].T@X[tr]+2*lam*K0
        K=U@((U.T@H@U)/(eig[:,None]+eig[None,:]+2*lam))@U.T
        if psd:
            d,V=eigh(K);K=(V*np.maximum(d,0))@V.T
        P[:,ch,1:modes+1]=(X@K).reshape(12,len(ch),modes)
    return P
results=[]
for modes in [3,5,8,12,20]:
 for joint in [False,True]:
  for reg in [.01,.03,.1,.3,1,3,10]:
   for psd in [False,True]:
    for mix in [0,.75]:
     P=np.array([sym_predict(good[good!=j],modes,joint,reg,psd,mix)[j] for j in good])
     err=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
     results.append((err,(modes,joint,reg,psd,mix),P))
results.sort(key=lambda r:r[0])
print('Best symmetric spectral models')
for r in results[:20]:print(r[:2])
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((results[0][2][:,:,1:4]-C[good,:,1:4])**2,axis=(1,2)))])
np.savez('/work/symmetric_cv.npz',scores=np.array([r[0] for r in results]),names=np.array([str(r[1]) for r in results]),preds=np.array([r[2] for r in results]))
import inspect
with open('/work/symmetric_helper.py','w') as f:
 f.write("exec(open('/work/temporal_helpers.py').read())\nfrom scipy.linalg import eigh\n")
 f.write("original=C0.copy();B=z['W2'];B0=ini['W2'];R=np.linalg.pinv(B)@B0\n")
 f.write("R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)));R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1\n")
 f.write(inspect.getsource(sym_predict))
```

> **Reviewer note on this step (code): allowed.** A symmetric operator is fitted between init and trained weights.

**Test harness** (ran the program)

~~~~text
Best symmetric spectral models
(np.float64(0.7252750809812826), (12, False, 10, True, 0.75))
(np.float64(0.7253245166346756), (12, False, 3, True, 0.75))
(np.float64(0.7286201168179942), (12, False, 10, False, 0.75))
(np.float64(0.7299603325167994), (12, False, 3, False, 0.75))
(np.float64(0.7320174355657273), (3, False, 10, False, 0.75))
(np.float64(0.7320174355657273), (3, False, 10, True, 0.75))
(np.float64(0.7354165835768414), (20, False, 10, True, 0.75))
(np.float64(0.7365068975763036), (3, False, 3, False, 0.75))
(np.float64(0.7365068975763038), (3, False, 3, True, 0.75))
(np.float64(0.7379082880674951), (5, False, 10, True, 0.75))
(np.float64(0.7379106728599275), (5, False, 10, False, 0.75))
(np.float64(0.7389817572559372), (20, False, 10, False, 0.75))
(np.float64(0.7436183778856971), (12, False, 3, True, 0))
(np.float64(0.7437630787598775), (12, True, 10, True, 0.75))
(np.float64(0.7437977652684483), (5, True, 10, True, 0.75))
(np.float64(0.7438017919649327), (5, True, 10, False, 0.75))
(np.float64(0.7440745084085825), (3, True, 10, True, 0.75))
(np.float64(0.744074508408584), (3, True, 10, False, 0.75))
(np.float64(0.746492632654442), (8, False, 10, True, 0.75))
(np.float64(0.7475141841122368), (12, True, 10, False, 0.75))
Best per-row low-mode RMSE [[ 0.          0.15446991]
 [ 1.          0.16099906]
 [ 2.          0.16538688]
 [ 4.          0.26876058]
 [ 5.          0.17424441]
 [ 6.          0.1353739 ]
 [ 7.          0.25704338]
 [ 9.          0.19503897]
 [10.          0.13714635]]

[passes left 50 of 50; replies left 73 of 90; tool time used 219 s of 3600 s]
~~~~

### Step 18: Astra

The symmetric operator did not improve the weight reconstruction score. I’ll make one further comparison: correcting the spectral estimates using residual relationships among the intact units’ downstream weight columns.

```python
# WHY: Test downstream-weight kernel corrections to spectral weight estimates, with nested held-out weight validation.
exec(open('/work/temporal_helpers.py').read())
B=z['W2'];B0=ini['W2'];D=B-B0
R=np.linalg.pinv(B)@B0
R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1
C0=np.einsum('jk,kcf->jcf',np.eye(12)+.75*R,C0)
cache={}
def base(tr):
    key=tuple(sorted(tr))
    if key not in cache:cache[key]=spectral(np.array(key),.1,False,False,.5)
    return cache[key]
folds=[]
for j in good:
    tr=good[good!=j]
    P0=base(tr)
    # Cross-fitted residual targets: all are stored healthy weight coefficients.
    E=np.array([C[k]-base(tr[tr!=k])[k] for k in tr]).reshape(len(tr),-1)
    folds.append((j,tr,P0,E))
features={
 'B':B.T,'dB':D.T,'W3B':(z['W3']@B).T,
 'T':((z['W4']-z['W4'].mean(axis=0))@z['W3']@B).T,
 'dT':((z['W4']-ini['W4'])@(z['W3']-ini['W3'])@B).T,
 'positive':(z['W4']@np.maximum(z['W3'],0)@B).T,
 'init_low':C0[:,:,1:8].reshape(12,-1),
 'init_DC':np.c_[C0[:,:,0],ini['b1']],
}
records=[]
for name,F in features.items():
 F=F-F.mean(axis=0)
 U,s,V=np.linalg.svd(F,full_matrices=False)
 for remove in [0,1,2,3]:
  for whitening in [0,.5,1]:
   ff=U[:,remove:]*s[None,remove:]**(1-whitening)
   K=ff@ff.T;K/=np.trace(K)/12
   for alpha in [.01,.1,1,10,100]:
    for intercept in [False,True]:
     for strength in [.25,.5,1]:
      pp=[]
      for j,tr,P0,E in folds:
       A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
       if intercept:
        ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),E])
        mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
        coeff=ai[:,1:]-ai[:,[0]]*mean
       else:
        mean=np.zeros(96);coeff=np.linalg.solve(A,E)
       correction=(mean+K[j,tr]@coeff).reshape(2,48)
       P=P0[j]+strength*correction
       pp.append(P)
      pp=np.array(pp)
      err=np.mean(np.sum((pp-C[good])**2*weight,axis=(1,2)))
      records.append((err,(name,remove,whitening,alpha,intercept,strength),pp))
records.sort(key=lambda r:r[0])
print('Best residual weight-prediction models')
for r in records[:20]:print(r[:2])
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((records[0][2][:,:,1:4]-C[good,:,1:4])**2,axis=(1,2)))])
np.savez('/work/residual_cv.npz',scores=np.array([r[0] for r in records]),names=np.array([str(r[1]) for r in records]),preds=np.array([r[2] for r in records]))
np.savez('/work/residual_features.npz',**features)
# Save base and cross-fitted weight residuals for constructing a selected repair.
P0=base(good)
E=np.array([C[k]-base(good[good!=k])[k] for k in good]).reshape(len(good),-1)
np.savez('/work/residual_base.npz',base=P0,E=E)
```

> **Reviewer note on this step (code): allowed.** Residual regression is done on weight coefficients only.

**Test harness** (ran the program)

~~~~text
Best residual weight-prediction models
(np.float64(0.6141366756787021), ('dT', 0, 0.5, 0.01, False, 0.5))
(np.float64(0.61890899296255), ('dT', 0, 0.5, 0.1, False, 0.5))
(np.float64(0.6231097164361451), ('B', 0, 0.5, 0.01, False, 0.5))
(np.float64(0.624900125814641), ('init_DC', 0, 1, 0.01, False, 0.25))
(np.float64(0.6249282406786318), ('init_DC', 0, 0.5, 0.01, False, 0.25))
(np.float64(0.6250176721453804), ('init_DC', 0, 0, 0.01, False, 0.25))
(np.float64(0.6273727113015123), ('dT', 0, 0.5, 0.01, False, 0.25))
(np.float64(0.6288295469250793), ('B', 0, 0.5, 0.1, False, 0.5))
(np.float64(0.6292293396104842), ('init_low', 2, 0.5, 0.1, False, 0.25))
(np.float64(0.6324732911900725), ('init_DC', 0, 1, 0.1, False, 0.25))
(np.float64(0.6325084529631447), ('init_low', 2, 0, 0.1, False, 0.25))
(np.float64(0.6326776496175976), ('init_DC', 0, 1, 0.01, False, 0.5))
(np.float64(0.6327361824680673), ('init_DC', 0, 0.5, 0.1, False, 0.25))
(np.float64(0.632738936858386), ('init_DC', 0, 0.5, 0.01, False, 0.5))
(np.float64(0.6327588030892856), ('init_DC', 0, 0, 0.01, False, 0.5))
(np.float64(0.6334746366949958), ('init_DC', 0, 0, 0.1, False, 0.25))
(np.float64(0.6337230763428846), ('init_DC', 0, 1, 0.1, False, 0.5))
(np.float64(0.6337960299823633), ('init_DC', 1, 0, 0.1, False, 0.5))
(np.float64(0.6338760612738726), ('init_DC', 1, 0.5, 0.1, False, 0.5))
(np.float64(0.6339384527133443), ('init_DC', 1, 1, 0.1, False, 0.5))
Best per-row low-mode RMSE [[ 0.          0.12650836]
 [ 1.          0.14042518]
 [ 2.          0.0978384 ]
 [ 4.          0.27189016]
 [ 5.          0.1282703 ]
 [ 6.          0.12428922]
 [ 7.          0.25663967]
 [ 9.          0.19350572]
 [10.          0.11477437]]

[stderr]
/work/_block.py:51: RuntimeWarning: invalid value encountered in divide
  K=ff@ff.T;K/=np.trace(K)/12

[passes left 50 of 50; replies left 72 of 90; tool time used 222 s of 3600 s]
~~~~

### Step 19: Astra

I’ll check one more mechanistic signal: whether the intact units’ learned bias changes align with bias changes in the next layer. If useful, that would provide a more direct repair estimate for the three missing biases.

```python
# WHY: Test cross-layer update reciprocity using only initial and trained weight/bias tensors.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
B=z['W2'];B0=ini['W2'];D=B-B0;db=z['b2']-ini['b2']
y=z['b1']-ini['b1']
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print('Bias-update predictors and correlations')
features={}
for name,M in [('initial',B0),('final',B),('average',(B+B0)/2),('delta',D)]:
    for vn,v in [('db2',db),('b2',z['b2'])]:
        p=M.T@v
        features[name+'/'+vn]=p
        scale=p[good]@y[good]/(p[good]@p[good])
        print(name,vn,'corr',np.corrcoef(p[good],y[good])[0,1],
              'gain',scale,'bias repair',ini['b1'][bad]+scale*p[bad])
# Direct low-frequency update deconvolution from W2 changes.
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
for modes in [1,2,3,4,5]:
    X=C0[:,:,:modes].reshape(12,-1)
    for name,M in [('initial',B0),('final',B),('average',(B+B0)/2)]:
        G=M.T@D
        P=G@np.linalg.pinv(X.T)
        Y=(C[:,:,:modes]-C0[:,:,:modes]).reshape(12,-1)
        coef=np.sum(P[good]*Y[good])/np.sum(P[good]**2)
        corr=np.corrcoef(P[good].ravel(),Y[good].ravel())[0,1]
        print('Update deconvolution',modes,name,'gain',coef,'corr',corr)
np.savez('/work/update_bias_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Bias updates are related across layers using weights only.

**Test harness** (ran the program)

~~~~text
Bias-update predictors and correlations
initial db2 corr 0.8229727802392884 gain 0.03638483569328956 bias repair [-0.1078   0.04595 -0.02813]
initial b2 corr 0.7724557513554635 gain 0.03894297730686314 bias repair [-0.12345  0.07333 -0.02311]
final db2 corr 0.84484284438663 gain 0.04717759618258371 bias repair [-0.11211  0.05982 -0.03675]
final b2 corr 0.8304397874424959 gain 0.03772971108743964 bias repair [-0.11967  0.08338 -0.01485]
average db2 corr 0.8452540848140593 gain 0.04393096709552332 bias repair [-0.11269  0.05253 -0.03712]
average b2 corr 0.8260516900368104 gain 0.039664584993010774 bias repair [-0.12346  0.07963 -0.0211 ]
delta db2 corr 0.6889428037689863 gain 0.18967489661931483 bias repair [-0.03399  0.09785  0.09461]
delta b2 corr 0.4417677456380269 gain 0.08430189128684615 bias repair [-0.06176  0.06869  0.05745]
Update deconvolution 1 initial gain 0.048701805098438744 corr 0.5132124231184234
Update deconvolution 1 final gain 0.019592700205176124 corr 0.721111374163655
Update deconvolution 1 average gain 0.029780205249118015 corr 0.6884233747003404
Update deconvolution 2 initial gain 0.036162389769430404 corr 0.4430774247118775
Update deconvolution 2 final gain 0.01540043976662289 corr 0.5946469813899383
Update deconvolution 2 average gain 0.022854078954972146 corr 0.5691533468712707
Update deconvolution 3 initial gain 0.03148038000085283 corr 0.4514980939671256
Update deconvolution 3 final gain 0.014934322775431459 corr 0.6022614912886451
Update deconvolution 3 average gain 0.021443750801011803 corr 0.5738966605987661
Update deconvolution 4 initial gain 0.018552015083498075 corr 0.3433221649253052
Update deconvolution 4 final gain 0.012406110235041084 corr 0.5342526123013913
Update deconvolution 4 average gain 0.01660797001488319 corr 0.4937508397448188
Update deconvolution 5 initial gain 0.017364296863723844 corr 0.3832582099255116
Update deconvolution 5 final gain 0.012034818914347472 corr 0.5555773727013961
Update deconvolution 5 average gain 0.0166245253041363 corr 0.5324593634297269

[passes left 50 of 50; replies left 71 of 90; tool time used 223 s of 3600 s]
~~~~

### Step 20: Astra

The cross-layer bias updates are correlated with the intact bias changes. I’ll validate that signal with an intercept, and compare forward versus inverse alignment of the mean-weight components to downstream templates.

```python
# WHY: Validate bias-update and low-rank forward weight-alignment estimators against intact stored weights.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
up=np.load('/work/update_bias_features.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Bias update regression, held-out weight RMSE')
brecords=[]
for name in up.files:
    X=np.c_[np.ones(12),up[name]]
    for prior in [0,.5,1]:
        target=z['b1']-prior*ini['b1']
        P=[]
        for j in good:
            tr=good[good!=j]
            coef=np.linalg.lstsq(X[tr],target[tr],rcond=None)[0]
            P.append(prior*ini['b1'][j]+X[j]@coef)
        coef=np.linalg.lstsq(X[good],target[good],rcond=None)[0]
        pb=prior*ini['b1'][bad]+X[bad]@coef
        err=np.mean((np.array(P)-z['b1'][good])**2)
        brecords.append((err,name,prior,pb,np.array(P),coef))
for r in sorted(brecords,key=lambda r:r[0])[:10]:print(r[:4], 'coef',r[5])
np.savez('/work/update_bias_cv.npz',mse=np.array([r[0] for r in brecords]),
         names=np.array([str(r[1:3]) for r in brecords]),
         pred=np.array([r[3] for r in brecords]),loo=np.array([r[4] for r in brecords]))
f=np.load('/work/DC_features.npz')
features={k:f[k] for k in f.files if k!='Y'}
B=z['W2'];B0=ini['W2']
V4=z['W4']-z['W4'].mean(axis=0)
for bname,Bb in [('initial',B0),('average',(B+B0)/2),('final',B)]:
    features['path/'+bname]=(V4@z['W3']@Bb).T
    features['delta/'+bname]=((z['W4']-ini['W4'])@(z['W3']-ini['W3'])@Bb).T
records=[]
for name,F in features.items():
    F=F-F.mean(axis=0)
    U,s,V=np.linalg.svd(F,full_matrices=False)
    for whiten in [0,.5,1]:
        X=U*s[None,:]**(1-whiten)
        for ntarget in [2,3]:
            for ridge in [0,.01,.1,1]:
                P=[]
                def predict(tr,te):
                    ym=Y[tr,:ntarget].mean(axis=0);xm=X[tr].mean(axis=0)
                    yy=Y[tr,:ntarget]-ym;xx=X[tr]-xm
                    L=np.linalg.solve(yy.T@yy+ridge*np.eye(ntarget),yy.T@xx)
                    yp=ym+(X[te]-xm)@np.linalg.pinv(L)
                    return yp
                for j in good:P.append(predict(good[good!=j],[j])[0])
                P=np.array(P)
                mse=np.mean((P-Y[good,:ntarget])**2,axis=0)
                pb=predict(good,bad)
                records.append(((name,whiten,ntarget,ridge),mse,P,pb))
for out in [0,1]:
    order=sorted(range(len(records)),key=lambda k:records[k][1][out])
    print('Forward alignment output',out)
    for k in order[:10]:
        r=records[k];print(r[0],np.sqrt(r[1][out]),r[3][:,out])
np.savez('/work/forward_dc_cv.npz',names=np.array([str(r[0]) for r in records]),
         mse=np.array([np.pad(r[1],(0,3-len(r[1])),constant_values=np.nan) for r in records]),
         loo=np.array([np.pad(r[2],((0,0),(0,3-r[2].shape[1])),constant_values=np.nan) for r in records]),
         pred=np.array([np.pad(r[3],((0,0),(0,3-r[3].shape[1])),constant_values=np.nan) for r in records]))
```

> **Reviewer note on this step (code): allowed.** This is a weight-to-weight regression.

**Test harness** (ran the program)

~~~~text
Bias update regression, held-out weight RMSE
(np.float64(0.005617984744009779), 'average/db2', 0, array([ 0.0428,  0.2122, -0.0633])) coef [0.1864 0.1358]
(np.float64(0.0062524237291478645), 'final/db2', 0, array([ 0.0467,  0.1938, -0.0358])) coef [0.1564 0.1128]
(np.float64(0.006675451688271903), 'average/db2', 0.5, array([ 0.004 ,  0.2104, -0.0358])) coef [0.1654 0.1213]
(np.float64(0.006763952434910014), 'final/db2', 0.5, array([ 0.0075,  0.1946, -0.0116])) coef [0.139  0.1012]
(np.float64(0.007583415144221639), 'initial/db2', 0, array([ 0.0373,  0.2295, -0.0967])) coef [0.2218 0.1614]
(np.float64(0.008289376011913473), 'final/b2', 0.5, array([-0.0162,  0.2816,  0.0255])) coef [0.1569 0.0988]
(np.float64(0.009017571827840212), 'final/b2', 0, array([0.0207, 0.2877, 0.0061])) coef [0.1747 0.1088]
(np.float64(0.009116080516849208), 'initial/db2', 0.5, array([-0.0009,  0.225 , -0.065 ])) coef [0.196  0.1434]
(np.float64(0.00924419816081658), 'average/b2', 0, array([ 0.0038,  0.2945, -0.0198])) coef [0.1834 0.1245]
(np.float64(0.009449247055576572), 'average/b2', 0.5, array([-0.0312,  0.2861,  0.0025])) coef [0.1638 0.1122]
Forward alignment output 0
('path/initial', 0.5, 3, 0.1) 0.061519140649140595 [-0.0011 -0.3621  0.4518]
('delta/initial', 0.5, 3, 0.1) 0.06195420274002612 [ 0.0137 -0.3874  0.5183]
('dT', 0.5, 3, 0.1) 0.06403286045207374 [-0.0783 -0.3903  0.5555]
('delta/initial', 0, 2, 0.01) 0.0702294769441709 [-0.0771 -0.3011  0.5353]
('path/initial', 0.5, 2, 0.1) 0.07197240185474224 [-0.0014 -0.3419  0.4462]
('path/initial', 0, 2, 0.01) 0.07319663356287041 [-0.0801 -0.2967  0.4939]
('delta/initial', 0.5, 2, 0.1) 0.07651781096034642 [ 0.0148 -0.3586  0.5221]
('delta/initial', 0, 3, 0.01) 0.07676944713366558 [-0.0757 -0.2888  0.5387]
('delta/average', 0, 2, 0.01) 0.0797785841832609 [-0.089  -0.3303  0.5287]
('path/initial', 0, 3, 0.01) 0.08061233859645092 [-0.0786 -0.2792  0.4891]
Forward alignment output 1
('path/average', 0, 3, 0.1) 0.12338591924104318 [ 0.3178 -0.1123  0.1015]
('W3B', 0.5, 2, 1) 0.12728133110112413 [ 0.1775 -0.0394  0.4845]
('centerT', 0, 3, 0.1) 0.12888497392153137 [ 0.1553 -0.0791  0.2063]
('path/final', 0, 3, 0.1) 0.12888497392153137 [ 0.1553 -0.0791  0.2063]
('init_DC', 1, 2, 0) 0.13865214455372657 [0.2331 0.3385 0.0876]
('init_DC', 1, 2, 0.01) 0.13866564475765306 [0.2175 0.3241 0.1067]
('path/initial', 0.5, 2, 0.1) 0.14437325159712383 [ 0.4051  0.1533 -0.0776]
('centerT', 0.5, 2, 0.1) 0.14460815757038417 [0.2265 0.2083 0.0285]
('path/final', 0.5, 2, 0.1) 0.14460815757038417 [0.2265 0.2083 0.0285]
('path/initial', 0.5, 3, 0.1) 0.14604001420334956 [ 0.4057  0.1081 -0.0651]

[passes left 50 of 50; replies left 70 of 90; tool time used 225 s of 3600 s]
~~~~

### Step 21: Astra

Forward alignment through the original outgoing weights substantially improved held-out mean-heart-rate reconstruction. I’ll check that result’s row-by-row errors and test the same initialization-aware paths for the step means and biases.

```python
# WHY: Refine and inspect initialization-aware weight alignment, scoring only held-out intact weights.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
fw=np.load('/work/forward_dc_cv.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for out in [0,2]:
    order=np.argsort(np.nan_to_num(fw['mse'][:,out],nan=np.inf))
    print('Forward output',out)
    for j in order[:8]:
        print(fw['names'][j],np.sqrt(fw['mse'][j,out]),fw['pred'][j,:,out])
    j=order[0]
    print('LOO',np.c_[good,fw['loo'][j,:,out],Y[good,out]])
B=z['W2'];B0=ini['W2'];V4=z['W4']-z['W4'].mean(axis=0)
def kernel(F):
    F=F-F.mean(axis=0);K=F@F.T
    return K/(np.trace(K)/12)
init=np.c_[C0[:,:,0],ini['b1']]
KI=kernel(np.c_[init,np.tanh(init/.04)*.04])
up=np.load('/work/update_bias_features.npz')
KU=kernel(np.c_[up['average/db2'],up['average/b2']])
records=[]
for frac in [0,.25,.5,.75,1]:
 Bb=B0+frac*(B-B0)
 for n4,Vv4 in [('final',V4),('delta',z['W4']-ini['W4']),
                ('positive',np.maximum(z['W4'],0))]:
  for n3,Vv3 in [('final',z['W3']),('delta',z['W3']-ini['W3']),
                 ('negative',np.minimum(z['W3'],0))]:
   F=(Vv4@Vv3@Bb).T;F-=F.mean(axis=0)
   U,s,V=np.linalg.svd(F,full_matrices=False)
   for white in [0,.5]:
    K0=kernel(U*s[None,:]**(1-white))
    for kn,KK in [('none',0*KI),('init',KI),('update',KU)]:
     for blend in ([0] if kn=='none' else [.03,.1,.3,1]):
      K=(K0+blend*KK)/(1+blend)
      for alpha in [.001,.01,.1,1]:
       pp=[]
       for j in good:
        tr=good[good!=j]
        A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
        ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),Y[tr]])
        mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
        coeff=ai[:,1:]-ai[:,[0]]*mean
        pp.append(mean+K[j,tr]@coeff)
       pp=np.array(pp);mse=np.mean((pp-Y[good])**2,axis=0)
       A=K[np.ix_(good,good)]+alpha*np.eye(len(good))
       ai=np.linalg.solve(A,np.c_[np.ones(len(good)),Y[good]])
       mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
       coeff=ai[:,1:]-ai[:,[0]]*mean
       pb=mean+K[np.ix_(bad,good)]@coeff
       records.append(((frac,n4,n3,white,kn,blend,alpha),mse,pp,pb))
mse=np.array([r[1] for r in records]);pred=np.array([r[3] for r in records]);loo=np.array([r[2] for r in records])
np.savez('/work/initpath_dc_cv.npz',mse=mse,pred=pred,loo=loo,names=np.array([str(r[0]) for r in records]))
for out in [0,1,2]:
    order=np.argsort(mse[:,out])
    print('Initialization-path inverse models output',out)
    shown=set()
    for ix in order:
        key=records[ix][0][:6]
        if key in shown:continue
        shown.add(key)
        print(records[ix][0],mse[ix,out]**.5,pred[ix,:,out])
        if len(shown)==10:break
    ix=order[0]
    print('LOO',np.c_[good,loo[ix,:,out],Y[good,out]])
```

> **Reviewer note on this step (code): allowed.** Weight-product features predict weight entries.

**Test harness** (ran the program)

~~~~text
Forward output 0
('path/initial', 0.5, 3, 0.1) 0.061519140649140595 [-0.0011 -0.3621  0.4518]
('delta/initial', 0.5, 3, 0.1) 0.06195420274002612 [ 0.0137 -0.3874  0.5183]
('dT', 0.5, 3, 0.1) 0.06403286045207374 [-0.0783 -0.3903  0.5555]
('delta/initial', 0, 2, 0.01) 0.0702294769441709 [-0.0771 -0.3011  0.5353]
('path/initial', 0.5, 2, 0.1) 0.07197240185474224 [-0.0014 -0.3419  0.4462]
('path/initial', 0, 2, 0.01) 0.07319663356287041 [-0.0801 -0.2967  0.4939]
('delta/initial', 0.5, 2, 0.1) 0.07651781096034642 [ 0.0148 -0.3586  0.5221]
('delta/initial', 0, 3, 0.01) 0.07676944713366558 [-0.0757 -0.2888  0.5387]
LOO [[ 0.     -0.162  -0.1259]
 [ 1.     -0.1748 -0.1032]
 [ 2.     -0.1493 -0.0651]
 [ 4.      0.3538  0.4523]
 [ 5.     -0.0202 -0.1079]
 [ 6.     -0.0778 -0.1331]
 [ 7.     -0.0302 -0.0328]
 [ 9.     -0.1865 -0.1932]
 [10.     -0.0314 -0.0242]]
Forward output 2
('W3B', 0, 3, 0) 0.12088682425538796 [ 0.0739  0.1175 -0.0257]
('W3B', 0, 3, 0.01) 0.12492446193705879 [ 0.0735  0.1184 -0.0282]
('posT', 0, 3, 0) 0.13008188320468722 [ 0.0694 -0.0268  0.1084]
('posT', 0.5, 3, 0) 0.13130105421862015 [0.1029 0.0036 0.043 ]
('posT', 0.5, 3, 0.01) 0.13444839820979576 [ 0.0978 -0.0016  0.0535]
('dT', 0.5, 3, 0) 0.13632971623579881 [0.0412 0.075  0.0636]
('W3B', 0.5, 3, 0) 0.13678441299552904 [0.063  0.0889 0.0095]
('W3B', 0.5, 3, 0.01) 0.1374444928142291 [0.0629 0.0896 0.0085]
LOO [[ 0.      0.0317 -0.2086]
 [ 1.     -0.1406 -0.1251]
 [ 2.      0.1094  0.0427]
 [ 4.      0.2171  0.1972]
 [ 5.      0.0584  0.0965]
 [ 6.     -0.0673 -0.0988]
 [ 7.      0.1088  0.0939]
 [ 9.     -0.0194  0.0502]
 [10.      0.1138  0.3611]]
Initialization-path inverse models output 0
(0, 'final', 'final', 0, 'update', 1, 0.001) 0.11507499179104097 [ 0.0006 -0.2422  0.2849]
(0, 'final', 'final', 0, 'update', 0.3, 0.001) 0.11634536723377077 [-0.0059 -0.2366  0.2934]
(0.25, 'final', 'final', 0, 'update', 1, 0.001) 0.1170496393936695 [-0.0014 -0.2504  0.2953]
(0.25, 'final', 'final', 0, 'update', 0.3, 0.001) 0.11879532729591596 [-0.0058 -0.2441  0.3029]
(0, 'final', 'final', 0, 'update', 0.1, 0.001) 0.11934103306096246 [-0.0076 -0.231   0.2961]
(0, 'final', 'delta', 0, 'update', 1, 0.001) 0.11998977215006244 [ 0.0085 -0.2427  0.298 ]
(0, 'final', 'delta', 0, 'update', 0.3, 0.001) 0.12062468371451014 [ 0.0043 -0.2372  0.3023]
(0.25, 'final', 'delta', 0, 'update', 1, 0.001) 0.12070099613919293 [ 0.0053 -0.2555  0.3143]
(0.25, 'final', 'delta', 0, 'update', 0.3, 0.001) 0.12205436199486183 [ 0.0026 -0.2494  0.3177]
(0.25, 'final', 'final', 0, 'update', 0.1, 0.001) 0.12280472957118096 [-0.0062 -0.2369  0.3046]
LOO [[ 0.     -0.1348 -0.1259]
 [ 1.     -0.1948 -0.1032]
 [ 2.     -0.0954 -0.0651]
 [ 4.      0.1354  0.4523]
 [ 5.     -0.0468 -0.1079]
 [ 6.     -0.066  -0.1331]
 [ 7.     -0.0243 -0.0328]
 [ 9.     -0.1632 -0.1932]
 [10.     -0.0381 -0.0242]]
Initialization-path inverse models output 1
(0.75, 'final', 'negative', 0, 'none', 0, 0.001) 0.09486597475469483 [0.0674 0.345  0.0
... [2408 more characters in messages.jsonl]
~~~~

### Step 22: Astra

I’ll extend the temporal residual check to initialization-aware downstream paths. This is the last broad model comparison before assembling the repair.

```python
# WHY: Test whether initialization-aware downstream weight paths improve prediction of missing temporal weight coefficients.
exec(open('/work/temporal_helpers.py').read())
B=z['W2'];B0=ini['W2'];D=B-B0
R=np.linalg.pinv(B)@B0
R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1
C0=np.einsum('jk,kcf->jcf',np.eye(12)+.75*R,C0)
cache={}
def base(tr):
    key=tuple(sorted(tr))
    if key not in cache:cache[key]=spectral(np.array(key),.1,False,False,.5)
    return cache[key]
folds=[]
for j in good:
    tr=good[good!=j]
    P0=base(tr)
    E=np.array([C[k]-base(tr[tr!=k])[k] for k in tr]).reshape(len(tr),-1)
    folds.append((j,tr,P0,E))
features={}
for frac in [0,.5,1]:
 Bb=B0+frac*D
 for n4,V4 in [('final',z['W4']),('delta',z['W4']-ini['W4'])]:
  V4=V4-V4.mean(axis=0)
  for n3,V3 in [('final',z['W3']),('delta',z['W3']-ini['W3']),('initial',ini['W3']),('negative',np.minimum(z['W3'],0))]:
   features[str((frac,n4,n3))]=(V4@V3@Bb).T
records=[]
for name,F in features.items():
 F=F-F.mean(axis=0)
 U,s,V=np.linalg.svd(F,full_matrices=False)
 for remove in [0,1,2]:
  for whitening in [0,.5,1]:
   ff=U[:,remove:]*s[None,remove:]**(1-whitening)
   K=ff@ff.T;K/=np.trace(K)/12
   for alpha in [.01,.1,1,10]:
    for strength in [.25,.5,1]:
     pp=[]
     for j,tr,P0,E in folds:
      coeff=np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),E)
      P=P0[j]+strength*(K[j,tr]@coeff).reshape(2,48)
      pp.append(P)
     pp=np.array(pp)
     err=np.mean(np.sum((pp-C[good])**2*weight,axis=(1,2)))
     records.append((err,(name,remove,whitening,alpha,strength),pp))
records.sort(key=lambda r:r[0])
print('Best initialization-path temporal corrections')
for r in records[:20]:print(r[:2])
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((records[0][2][:,:,1:4]-C[good,:,1:4])**2,axis=(1,2)))])
np.savez('/work/initpath_temporal_cv.npz',scores=np.array([r[0] for r in records]),
         names=np.array([str(r[1]) for r in records]),preds=np.array([r[2] for r in records]))
np.savez('/work/initpath_temporal_features.npz',**features)
```

> **Reviewer note on this step (code): allowed.** Only weight tensors are involved.

**Test harness** (ran the program)

~~~~text
Best initialization-path temporal corrections
(np.float64(0.5685115951049851), ("(0, 'final', 'initial')", 0, 0.5, 0.1, 1))
(np.float64(0.5696022492204634), ("(0, 'final', 'initial')", 0, 0.5, 0.01, 0.5))
(np.float64(0.5706687684984143), ("(0, 'final', 'initial')", 0, 0, 0.01, 0.5))
(np.float64(0.5798102393680475), ("(0.5, 'final', 'initial')", 0, 0.5, 0.01, 0.5))
(np.float64(0.5799912108472931), ("(0, 'final', 'initial')", 0, 0.5, 0.1, 0.5))
(np.float64(0.5817804386784589), ("(0, 'delta', 'initial')", 0, 0.5, 0.01, 0.5))
(np.float64(0.5824836491396332), ("(0, 'final', 'initial')", 0, 0, 0.1, 0.5))
(np.float64(0.5853510657798257), ("(0, 'final', 'initial')", 0, 0.5, 0.01, 1))
(np.float64(0.5866756207154216), ("(0.5, 'final', 'initial')", 0, 0, 0.01, 0.5))
(np.float64(0.589966758959094), ("(0, 'delta', 'initial')", 0, 0.5, 0.1, 0.5))
(np.float64(0.590284981573308), ("(0.5, 'final', 'initial')", 0, 0.5, 0.1, 0.5))
(np.float64(0.5923816926484881), ("(0, 'final', 'initial')", 0, 0.5, 1, 1))
(np.float64(0.5946198859451127), ("(0.5, 'final', 'initial')", 0, 0.5, 0.1, 1))
(np.float64(0.5951145493443364), ("(1, 'final', 'initial')", 0, 0.5, 0.01, 0.5))
(np.float64(0.5962962535878545), ("(0, 'delta', 'initial')", 0, 0.5, 0.1, 1))
(np.float64(0.5989947286637521), ("(0.5, 'delta', 'initial')", 0, 0.5, 0.01, 0.5))
(np.float64(0.5998112051172592), ("(0, 'final', 'initial')", 0, 0, 0.01, 0.25))
(np.float64(0.6001119448684671), ("(0, 'final', 'initial')", 0, 0, 1, 1))
(np.float64(0.6007179626345778), ("(0.5, 'final', 'initial')", 0, 0, 0.1, 0.5))
(np.float64(0.6020219021422794), ("(0, 'delta', 'initial')", 0, 0, 0.01, 0.5))
Best per-row low-mode RMSE [[ 0.          0.12544957]
 [ 1.          0.09235621]
 [ 2.          0.07472358]
 [ 4.          0.26472132]
 [ 5.          0.1312615 ]
 [ 6.          0.08011612]
 [ 7.          0.25308315]
 [ 9.          0.22989521]
 [10.          0.12480275]]

[passes left 50 of 50; replies left 68 of 90; tool time used 233 s of 3600 s]
~~~~

### Step 23: Astra

I’ll make a targeted check of cross-layer update reciprocity, including deeper-layer updates. This may resolve the remaining disagreement among the mean and bias estimates without using recordings or network outputs.

```python
# WHY: Derive and validate low-frequency and bias-update predictors from weight-update products across layers.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];V3=z['W3'];V30=ini['W3'];V4=z['W4'];V40=ini['W4']
dB=B-B0;d3=V3-V30;d4=V4-V40
features={}
for frac in [0,.5,1]:
 bb=B0+frac*dB
 for f3 in [0,.5,1]:
  v3=V30+f3*d3
  features[f'bias3/{frac}/{f3}']=bb.T@v3.T@(z['b3']-ini['b3'])
  for f4 in [0,1]:
   v4=V40+f4*d4
   features[f'bias4/{frac}/{f3}/{f4}']=bb.T@v3.T@v4.T@(z['b4']-ini['b4'])
 features[f'bias2/{frac}']=bb.T@(z['b2']-ini['b2'])
brecs=[]
for name,x in features.items():
 X=np.c_[np.ones(12),x]
 for prior in [0,.5,1]:
  target=z['b1']-prior*ini['b1']
  P=[]
  for j in good:
   tr=good[good!=j];coef=np.linalg.lstsq(X[tr],target[tr],rcond=None)[0]
   P.append(prior*ini['b1'][j]+X[j]@coef)
  coef=np.linalg.lstsq(X[good],target[good],rcond=None)[0]
  pb=prior*ini['b1'][bad]+X[bad]@coef
  mse=np.mean((np.array(P)-z['b1'][good])**2)
  brecs.append((mse,name,prior,pb,np.array(P)))
print('Best deeper-layer bias update predictors')
for r in sorted(brecs,key=lambda r:r[0])[:12]:print(r[:4])
# Deconvolve low-frequency weight updates through the known initialization.
grecs=[];gfeatures={}
for modes in [1,2,3,4,5]:
 X0=C0[:,:,:modes].reshape(12,-1)
 for pre in [0,.5,1]:
  bb=B0+pre*dB;v3=V30+pre*d3;v4=V40+pre*d4
  matrices={
   'layer2':bb.T@dB@np.linalg.pinv(X0.T),
   'layer3':bb.T@v3.T@d3@np.linalg.pinv((B0@X0).T),
   'layer4':bb.T@v3.T@v4.T@d4@np.linalg.pinv((V30@B0@X0).T),
  }
  for name,P in matrices.items():
   P=P.reshape(12,2,modes)
   gfeatures[f'{name}/{modes}/{pre}']=P
   target=C[:,:,:modes]-C0[:,:,:modes]
   corr=np.corrcoef(P[good].ravel(),target[good].ravel())[0,1]
   # Per-channel DC least squares, predicting actual stored coefficients.
   X=np.c_[np.ones(12),P[:,:,0]]
   pred=[] 
   for j in good:
    tr=good[good!=j]
    coef=np.linalg.lstsq(X[tr],Y[tr,:2],rcond=None)[0]
    pred.append(X[j]@coef)
   pred=np.array(pred)
   coef=np.linalg.lstsq(X[good],Y[good,:2],rcond=None)[0]
   pb=X[bad]@coef
   mse=np.mean((pred-Y[good,:2])**2,axis=0)
   grecs.append(((name,modes,pre),corr,mse,pb,pred))
print('Best deconvolved DC predictors')
for out in [0,1]:
 for r in sorted(grecs,key=lambda r:r[2][out])[:8]:
  print('output',out,r[0],'corr',r[1],'RMSE',r[2][out]**.5,'prediction',r[3][:,out])
np.savez('/work/gradient_features.npz',**gfeatures)
np.savez('/work/gradient_bias_features.npz',**features)
np.savez('/work/gradient_dc_cv.npz',names=np.array([str(r[0]) for r in grecs]),
         mse=np.array([r[2] for r in grecs]),pred=np.array([r[3] for r in grecs]),loo=np.array([r[4] for r in grecs]))
```

> **Reviewer note on this step (code): allowed.** Products of weight and bias tensors; no network input.

**Test harness** (ran the program)

~~~~text
Best deeper-layer bias update predictors
(np.float64(0.005617984744009779), 'bias2/0.5', 0, array([ 0.04280823,  0.21215069, -0.06325564]))
(np.float64(0.0062524237291478645), 'bias2/1', 0, array([ 0.04674158,  0.19376113, -0.03578932]))
(np.float64(0.006675451688271903), 'bias2/0.5', 0.5, array([ 0.0039707 ,  0.21044489, -0.03582435]))
(np.float64(0.006763952434910014), 'bias2/1', 0.5, array([ 0.00748851,  0.19455118, -0.01158297]))
(np.float64(0.007583415144221639), 'bias2/0', 0, array([ 0.03732153,  0.22951863, -0.09672715]))
(np.float64(0.009116080516849208), 'bias2/0', 0.5, array([-0.00088786,  0.22500591, -0.06498544]))
(np.float64(0.010666029297108724), 'bias2/1', 1, array([-0.03176456,  0.19534123,  0.01262337]))
(np.float64(0.01104654143364106), 'bias2/0.5', 1, array([-0.03486683,  0.2087391 , -0.00839305]))
(np.float64(0.013847389875951242), 'bias2/0', 1, array([-0.03909724,  0.2204932 , -0.03324374]))
(np.float64(0.018332234256143023), 'bias4/1/1/0', 1, array([ 0.21961513,  0.12470532, -0.13948625]))
(np.float64(0.019684498448401665), 'bias4/1/0.5/0', 1, array([ 0.21384059,  0.08623671, -0.08837561]))
(np.float64(0.022031936092467893), 'bias4/0/0.5/1', 0.5, array([-0.11940506, -0.04635208,  0.29778663]))
Best deconvolved DC predictors
output 0 ('layer4', 4, 1) corr 0.18219779343983528 RMSE 0.08116813747675994 prediction [-0.07388485 -0.205259    0.30164946]
output 0 ('layer4', 5, 0.5) corr 0.07534625465039636 RMSE 0.0820911057891264 prediction [-0.05204447 -0.19821497  0.2980045 ]
output 0 ('layer4', 5, 1) corr 0.056754873927973494 RMSE 0.08264608288588067 prediction [-0.05146014 -0.19939028  0.31970473]
output 0 ('layer4', 4, 0.5) corr 0.19960195979063794 RMSE 0.08961158273142067 prediction [-0.07597503 -0.19599264  0.29254253]
output 0 ('layer4', 2, 1) corr 0.16133216837347295 RMSE 0.14513977345521129 prediction [-0.10187975 -0.21261042  0.38173213]
output 0 ('layer4', 2, 0.5) corr 0.188523684766758 RMSE 0.14848106401350497 prediction [-0.0867435  -0.21513823  0.42417248]
output 0 ('layer4', 3, 1) corr 0.21999784155262317 RMSE 0.1496050065191987 prediction [-0.08438627 -0.20630045  0.36687171]
output 0 ('layer4', 1, 0.5) corr 0.4647428450930948 RMSE 0.15918266969143965 prediction [-0.09418213 -0.22836202  0.42790946]
output 1 ('layer2', 1, 1) corr 0.721111374163655 RMSE 0.15320948610647298 prediction [0.20464711 0.3831607  0.17568959]
output 1 ('layer2', 2, 1) corr 0.5946469813899383 RMSE 0.16293819688676575 prediction [0.02427885 0.2156392  0.40316166]
output 1 ('layer3', 2, 1) corr 0.622070391777783 RMSE 0.16487897288314135 prediction [0.15985351 0.08399123 0.34486323]
output 1 ('layer3', 2, 0.5) corr 0.6187704538718091 RMSE 0.16719799390107767 prediction [0.15750324 0.06620574 0.3829942 ]
output 1 ('layer2', 2, 0.5) corr 0.5691533468712707 RMSE 0.17316603835880467 prediction [0.03924015 0.25467542 0.39996337]
output 1 ('layer2', 1, 0.5) corr 0.6884233747003404 RMSE 0.1740917538197528 prediction [0.15988316 0.3598079  0.20807989]
o
... [320 more characters in messages.jsonl]
~~~~

### Step 24: Astra

The deeper update check did not improve the bias estimate. I’ll finish the targeted comparison using the original middle-layer weights, which were the most useful temporal signal, then assemble a conservative ensemble repair.

```python
# WHY: Complete targeted weight-only tests of initial-middle-layer paths and gradient-derived temporal corrections.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
def kernel(F):
    F=F-F.mean(axis=0);K=F@F.T
    return K/(np.trace(K)/12)
KI=kernel(np.c_[C0[:,:,0],ini['b1']])
up=np.load('/work/update_bias_features.npz')
KU=kernel(np.c_[up['average/db2'],up['average/b2']])
rec=[]
for frac in [0,.5,1]:
 Bb=ini['W2']+frac*(z['W2']-ini['W2'])
 for n4,V4 in [('final',z['W4']),('delta',z['W4']-ini['W4']),('positive',np.maximum(z['W4'],0))]:
  F=(V4@ini['W3']@Bb).T;F-=F.mean(axis=0)
  U,s,V=np.linalg.svd(F,full_matrices=False)
  for white in [0,.5,1]:
   K0=kernel(U*s[None,:]**(1-white))
   for kn,KK in [('none',0*KI),('init',KI),('update',KU)]:
    for blend in ([0] if kn=='none' else [.1,1]):
     K=(K0+blend*KK)/(1+blend)
     for alpha in [.001,.01,.1,1]:
      P=[]
      for j in good:
       tr=good[good!=j]
       ai=np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),np.c_[np.ones(len(tr)),Y[tr]])
       mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
       coeff=ai[:,1:]-ai[:,[0]]*mean
       P.append(mean+K[j,tr]@coeff)
      P=np.array(P)
      mse=np.mean((P-Y[good])**2,axis=0)
      ai=np.linalg.solve(K[np.ix_(good,good)]+alpha*np.eye(len(good)),np.c_[np.ones(len(good)),Y[good]])
      mean=ai[:,1:].sum(axis=0)/ai[:,0].sum();coeff=ai[:,1:]-ai[:,[0]]*mean
      pb=mean+K[np.ix_(bad,good)]@coeff
      rec.append(((frac,n4,white,kn,blend,alpha),mse,P,pb))
np.savez('/work/initial_middle_dc_cv.npz',names=np.array([str(r[0]) for r in rec]),
         mse=np.array([r[1] for r in rec]),loo=np.array([r[2] for r in rec]),pred=np.array([r[3] for r in rec]))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for out in range(3):
 print('Initial-middle-path output',out)
 for r in sorted(rec,key=lambda r:r[1][out])[:5]:print(r[0],r[1][out]**.5,r[3][:,out])
# Test additive gradient-derived features for the non-DC spectral coefficients.
baseline=np.load('/work/residual_base.npz')['base']
g=np.load('/work/gradient_features.npz')
weight=np.ones((2,48))*.15;weight[:,0]=0;weight[:,1:4]=[4,2,1];weight[:,4:10]=.5
grec=[]
for name in g.files:
 P=g[name];m=P.shape[-1]
 if m<3:continue
 for intercept in [False,True]:
  for ridge in [.01,.1,1,10]:
   pp=[]
   for j in good:
    tr=good[good!=j]
    pred=baseline[j].copy()
    for h in range(2):
     for f in range(1,m):
      X=np.c_[C0[:,h,f],P[:,h,f]]
      X=X/np.maximum(np.sqrt(np.mean(X[tr]**2,axis=0)),1e-12)
      if intercept:X=np.c_[X,np.ones(12)]
      coef=np.linalg.solve(X[tr].T@X[tr]+ridge*np.eye(X.shape[1]),X[tr].T@C[tr,h,f])
      pred[h,f]=X[j]@coef
    pp.append(pred)
   pp=np.array(pp)
   # Baseline outside the tested band is fixed; evaluate only this band's held-out weights.
   score=np.mean(np.sum((pp[:,:,1:m]-C[good,:,1:m])**2*weight[:,1:m],axis=(1,2)))
   grec.append((score,name,intercept,ridge,m,pp))
print('Best gradient-derived temporal models by bandwidth')
for m in [3,4,5]:
 selected=sorted((r for r in grec if r[4]==m),key=lambda r:r[0])
 for r in selected[:3]:print(r[:5])
```

> **Reviewer note on this step (code): allowed.** This is a weight-only regression.

**Test harness** (ran the program)

~~~~text
Initial-middle-path output 0
(1, 'delta', 0, 'update', 1, 0.001) 0.16325120936875326 [-0.1499  0.1072  0.1377]
(1, 'delta', 0, 'update', 1, 0.01) 0.1638269381832416 [-0.1492  0.1042  0.1371]
(1, 'final', 0, 'update', 1, 0.001) 0.16575793953199905 [-0.1543  0.0923  0.0804]
(1, 'final', 0, 'update', 1, 0.01) 0.16621609331266632 [-0.1531  0.0911  0.0803]
(0.5, 'delta', 0, 'update', 1, 0.001) 0.16696689732805528 [-0.1192  0.0956  0.0989]
Initial-middle-path output 1
(0, 'delta', 0.5, 'update', 1, 0.001) 0.18507349708423732 [ 0.3637 -0.0269  0.2792]
(0, 'delta', 0.5, 'update', 1, 0.01) 0.18530492318851396 [ 0.3622 -0.0277  0.2806]
(0, 'delta', 0, 'update', 1, 0.1) 0.1867736246277736 [0.3736 0.0132 0.2231]
(1, 'delta', 0.5, 'update', 1, 0.001) 0.18722488330842443 [ 0.4075 -0.0722  0.2019]
(1, 'delta', 0.5, 'update', 1, 0.01) 0.1875211984051821 [ 0.4059 -0.0725  0.2041]
Initial-middle-path output 2
(1, 'final', 0, 'update', 1, 0.001) 0.05790263427076226 [-0.0034  0.1669 -0.0549]
(0.5, 'final', 0, 'update', 1, 0.001) 0.05807928619257442 [-0.0142  0.1591 -0.0611]
(1, 'final', 0, 'update', 1, 0.01) 0.058613084315419665 [-0.0029  0.1687 -0.0541]
(0.5, 'final', 0, 'update', 1, 0.01) 0.05875862416052964 [-0.0133  0.1609 -0.0599]
(1, 'delta', 0, 'update', 1, 0.001) 0.061818266992212725 [ 0.0009  0.1439 -0.0547]
Best gradient-derived temporal models by bandwidth
(np.float64(0.5882663063790733), 'layer2/3/1', False, 1, 3)
(np.float64(0.6134396490038534), 'layer2/3/1', False, 10, 3)
(np.float64(0.6155807328935663), 'layer2/3/0.5', False, 1, 3)
(np.float64(0.4848589048331664), 'layer4/4/0', False, 1, 4)
(np.float64(0.49415771520180257), 'layer4/4/0', True, 1, 4)
(np.float64(0.5301679707488814), 'layer4/4/0', False, 0.1, 4)
(np.float64(0.5832039074138254), 'layer4/5/0', False, 1, 5)
(np.float64(0.6074243629728232), 'layer2/5/1', False, 1, 5)
(np.float64(0.6355881230520838), 'layer2/5/0.5', False, 1, 5)

[passes left 50 of 50; replies left 66 of 90; tool time used 238 s of 3600 s]
~~~~

### Step 25: Astra

I’ll now assemble the repair. The mean terms and biases will use a regularized ensemble of distinct weight-only estimators; the temporal components will use the best-supported initialization-aware spectral models. Only units 3, 8, and 11 will change.

```python
# WHY: Assemble the repaired rows from weight-only validated estimators, preserving every unflagged source value exactly.
import numpy as np, ast, json
from scipy.fft import dct,idct
from scipy.optimize import minimize
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
files={
 'forward':'/work/forward_dc_cv.npz',
 'gradient':'/work/gradient_dc_cv.npz',
 'dual':'/work/dual_dc_models.npz',
 'direct':'/work/dc_models.npz',
 'initpath':'/work/initpath_dc_cv.npz',
 'middle':'/work/initial_middle_dc_cv.npz',
 'update':'/work/update_bias_cv.npz'}
loaded={k:np.load(v) for k,v in files.items()}
def family(label,key,out,count=5,predicate=None):
    a=loaded[key]
    losses=a['mse'] if a['mse'].ndim==1 else a['mse'][:,out]
    ids=np.arange(len(losses))
    if predicate is not None:
        ids=np.array([j for j in ids if predicate(str(a['names'][j]))],dtype=int)
    ids=ids[np.argsort(np.nan_to_num(losses[ids],nan=np.inf))[:count]]
    if a['mse'].ndim==1:
        loo=a['loo'][ids].mean(axis=0);pred=a['pred'][ids].mean(axis=0)
    else:
        loo=a['loo'][ids,:,out].mean(axis=0);pred=a['pred'][ids,:,out].mean(axis=0)
    return label,loo,pred,[str(a['names'][j]) for j in ids]
groups=[
 [family('forward templates','forward',0,8),
  family('update deconvolution','gradient',0,4),
  family('dual templates','dual',0,6),
  family('initial-path inverse','initpath',0,6)],
 [family('delta templates','direct',1,10),
  family('inhibitory templates','initpath',1,8),
  family('forward templates','forward',1,5,lambda s: 'path/average' in s or 'centerT' in s or 'path/final' in s),
  family('update deconvolution','gradient',1,4),
  family('initial-middle templates','middle',1,5)],
 [family('initial-middle templates','middle',2,6),
  family('inhibitory delta templates','direct',2,10),
  family('initial-path templates','initpath',2,5,lambda s:"'positive', 'negative'" in s),
  family('bias update reciprocity','update',2,5)]
]
repair=np.zeros((3,3));dc_loo=np.zeros((len(good),3));metadata={}
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for out,group in enumerate(groups):
    P=np.stack([v[1] for v in group],axis=1)
    PB=np.stack([v[2] for v in group],axis=1)
    E=P-Y[good,out,None]
    cov=E.T@E/len(good)
    # Fixed covariance regularization discourages unstable, concentrated stacking.
    risk=cov+.25*np.diag(np.diag(cov))
    n=len(group)
    opt=minimize(lambda w:w@risk@w,np.ones(n)/n,jac=lambda w:2*risk@w,
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],
                 bounds=[(0,1)]*n,method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
    weights=opt.x
    repair[:,out]=PB@weights;dc_loo[:,out]=P@weights
    print('Output',out,'family weights',[(g[0],float(w)) for g,w in zip(group,weights)])
    print('Family RMSE',np.sqrt(np.diag(cov)),'ensemble RMSE',np.sqrt(np.mean((P@weights-Y[good,out])**2)))
    print('Repair values for units',bad,repair[:,out])
    metadata[str(out)]={'families':[g[0] for g in group],'weights':weights.tolist(),
                        'estimators':[g[3] for g in group]}
# Temporal ensemble: independently constructed weight-kernel corrections to the spectral baseline.
cv=np.load('/work/initpath_temporal_cv.npz')
f=np.load('/work/initpath_temporal_features.npz')
basefile=np.load('/work/residual_base.npz');base=basefile['base'];E=basefile['E']
ids=np.argsort(cv['scores'])[:12]
temporal=[];temporal_loo=[]
for ix in ids:
    name,remove,whitening,alpha,strength=ast.literal_eval(str(cv['names'][ix]))
    F=f[name];F=F-F.mean(axis=0)
    U,s,V=np.linalg.svd(F,full_matrices=False)
    ff=U[:,remove:]*s[None,remove:]**(1-whitening)
    K=ff@ff.T;K/=np.trace(K)/12
    coeff=np.linalg.solve(K[np.ix_(good,good)]+alpha*np.eye(len(good)),E)
    P=base+strength*(K[:,good]@coeff).reshape(12,2,48)
    temporal.append(P);temporal_loo.append(cv['preds'][ix])
P=np.mean(temporal,axis=0)
P[bad,:,0]=repair[:,:2]
A=z['W1'].copy();b=z['b1'].copy()
A[bad]=idct(P[bad],axis=-1,norm='ortho').reshape(3,96)
b[bad]=repair[:,2]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
np.savez('/work/assembled_diagnostics.npz',repair=repair,dc_loo=dc_loo,
         temporal_loo=np.mean(temporal_loo,axis=0),temporal_predictions=P)
metadata['temporal_models']=[str(cv['names'][j]) for j in ids]
metadata['localization']=[3,8,11]
metadata['initialization_seed']=2086815890
with open('/work/repair_design.json','w') as out:json.dump(metadata,out,indent=2)
print('Repaired row norms',np.linalg.norm(A[bad],axis=1))
print('Repaired first six DCT coefficients',P[bad,:,:6])
print('Unflagged weights exactly preserved',np.array_equal(A[good],z['W1'][good]),np.array_equal(b[good],z['b1'][good]))
print('Saved /work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Ensemble weights minimize held-out weight-reconstruction error, not behavior.

**Test harness** (ran the program)

~~~~text
Output 0 family weights [('forward templates', 0.7372008711915545), ('update deconvolution', 0.2627991288084456), ('dual templates', 1.2423915120994781e-17), ('initial-path inverse', 5.204170427930421e-18)]
Family RMSE [0.06388 0.08169 0.11965 0.11738] ensemble RMSE 0.06292221199190033
Repair values for units [ 3  8 11] [-0.04293 -0.30376  0.45391]
Output 1 family weights [('delta templates', 0.49145301041073414), ('inhibitory templates', 0.2999647349835495), ('forward templates', 5.874822929255789e-17), ('update deconvolution', 0.2085822546057165), ('initial-middle templates', 0.0)]
Family RMSE [0.10001 0.09395 0.12373 0.15197 0.18449] ensemble RMSE 0.08095773661577517
Repair values for units [ 3  8 11] [0.09885 0.17808 0.14236]
Output 2 family weights [('initial-middle templates', 0.466927730148463), ('inhibitory delta templates', 0.3982737841189646), ('initial-path templates', 0.12463622700506252), ('bias update reciprocity', 0.010162258727509933)]
Family RMSE [0.05885 0.06604 0.06534 0.07546] ensemble RMSE 0.05105280188598027
Repair values for units [ 3  8 11] [ 0.04301  0.09987 -0.07308]
Repaired row norms [0.7347  0.8934  1.02144]
Repaired first six DCT coefficients [[[-0.04293 -0.35166  0.05249 -0.29389  0.06817 -0.08612]
  [ 0.09885  0.00769  0.16794  0.06896 -0.15634  0.01807]]

 [[-0.30376 -0.31905 -0.4792  -0.1782  -0.09793 -0.07642]
  [ 0.17808  0.2816  -0.05872  0.02151 -0.07718  0.0955 ]]

 [[ 0.45391 -0.05435 -0.02729  0.38216 -0.00668 -0.12108]
  [ 0.14236  0.01701 -0.2159   0.02232 -0.31691  0.01142]]]
Unflagged weights exactly preserved True True
Saved /work/answer.npz

[passes left 50 of 50; replies left 65 of 90; tool time used 241 s of 3600 s]
~~~~

### Step 26: Astra

The assembled file preserves all nine unflagged units exactly. I’ll make a final weight-space calibration check to see whether the ensemble systematically understates temporal-filter magnitudes; this is not an accuracy test.

```python
# WHY: Check temporal-filter magnitude calibration using only held-out predictions of intact weight rows.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
diag=np.load('/work/assembled_diagnostics.npz')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
P=diag['temporal_loo'].copy()
P[:,:,0]=diag['dc_loo'][:,:2]
weight=np.ones((2,48))*.15;weight[:,0]=0;weight[:,1:4]=[4,2,1];weight[:,4:10]=.5
baseerr=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
print('Current non-DC held-out weight error',baseerr)
print('Rows: predicted/true total norm; predicted/true HR-low and step-low norms')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print(np.c_[good,np.linalg.norm(P.reshape(9,-1),axis=1),np.linalg.norm(C[good].reshape(9,-1),axis=1),
            np.linalg.norm(P[:,0,1:8],axis=1),np.linalg.norm(C[good,0,1:8],axis=1),
            np.linalg.norm(P[:,1,1:8],axis=1),np.linalg.norm(C[good,1,1:8],axis=1)])
records=[]
for cutoff in [4,8,12,48]:
 for separate in [False,True]:
  for power in [0,.125,.25,.375,.5,.75,1]:
   PP=P.copy()
   for k,j in enumerate(good):
    tr=good[good!=j]
    if separate:
     target=np.sqrt(np.mean(np.sum(C[tr,:,1:cutoff]**2,axis=2),axis=0))
     actual=np.sqrt(np.sum(PP[k,:,1:cutoff]**2,axis=1))
     scale=(target/np.maximum(actual,.05))**power
     PP[k,:,1:cutoff]*=scale[:,None]
    else:
     target=np.sqrt(np.mean(np.sum(C[tr,:,1:cutoff]**2,axis=(1,2))))
     actual=np.linalg.norm(PP[k,:,1:cutoff])
     PP[k,:,1:cutoff]*=(target/max(actual,.05))**power
   err=np.mean(np.sum((PP-C[good])**2*weight,axis=(1,2)))
   records.append((err,cutoff,separate,power,PP))
records.sort(key=lambda r:r[0])
print('Best magnitude calibrations')
for r in records[:12]:print(r[:4])
np.savez('/work/magnitude_calibration.npz',
         scores=np.array([r[0] for r in records]),
         configs=np.array([[r[1],int(r[2]),r[3]] for r in records]),
         loo=np.array([r[4] for r in records]))
```

> **Reviewer note on this step (code): allowed.** Magnitude calibration is scored on intact weights.

**Test harness** (ran the program)

~~~~text
Current non-DC held-out weight error 0.5711744422065782
Rows: predicted/true total norm; predicted/true HR-low and step-low norms
[[ 0.       1.12368  1.09825  0.79469  0.69027  0.36405  0.30015]
 [ 1.       1.07375  1.05365  0.40221  0.52023  0.34985  0.3901 ]
 [ 2.       0.85054  1.06147  0.59595  0.80111  0.26853  0.29744]
 [ 4.       0.93551  0.95736  0.5047   0.31776  0.45838  0.35151]
 [ 5.       0.79562  1.16034  0.35975  0.57424  0.24134  0.56036]
 [ 6.       1.03632  1.16586  0.59349  0.68292  0.36845  0.33065]
 [ 7.       0.78724  1.10952  0.49106  0.68063  0.26969  0.50732]
 [ 9.       1.042    1.10774  0.6417   0.46472  0.33762  0.66841]
 [10.       0.95653  1.16884  0.30153  0.48052  0.41976  0.5172 ]]
Best magnitude calibrations
(np.float64(0.5550482123570828), 4, True, 0.375)
(np.float64(0.5554236255721663), 4, True, 0.25)
(np.float64(0.5608991179491823), 4, True, 0.5)
(np.float64(0.5609648618472731), 8, True, 0.375)
(np.float64(0.5610315566557245), 4, True, 0.125)
(np.float64(0.5616190915354188), 8, True, 0.25)
(np.float64(0.563485652592745), 8, True, 0.5)
(np.float64(0.5648193416842923), 4, False, 0.25)
(np.float64(0.5650393611614258), 4, False, 0.375)
(np.float64(0.5651116197136528), 8, True, 0.125)
(np.float64(0.5653900898523276), 12, True, 0.25)
(np.float64(0.5665941071924652), 12, True, 0.375)

[passes left 50 of 50; replies left 64 of 90; tool time used 242 s of 3600 s]
~~~~

### Step 27: Astra

A small, partial magnitude correction improved held-out weight reconstruction. I’ll apply it only to the repaired rows’ first three nonconstant temporal modes, then verify the file’s invariants.

```python
# WHY: Apply the conservative weight-space magnitude calibration and verify exact preservation of unflagged parameters.
import numpy as np,json
from scipy.fft import dct,idct
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
diag=np.load('/work/assembled_diagnostics.npz')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
P=diag['temporal_predictions'].copy()
target=np.sqrt(np.mean(np.sum(C[good,:,1:4]**2,axis=2),axis=0))
actual=np.sqrt(np.sum(P[bad,:,1:4]**2,axis=2))
scale=(target[None,:]/np.maximum(actual,.05))**.25
for k,j in enumerate(bad):
    P[j,:,1:4]*=scale[k,:,None]
A=z['W1'].copy();b=z['b1'].copy()
A[bad]=idct(P[bad],axis=-1,norm='ortho').reshape(3,96)
b[bad]=diag['repair'][:,2]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A,b1=b)
with open('/work/repair_design.json') as f:design=json.load(f)
design['final_magnitude_calibration']={'DCT_modes':[1,2,3],'separate_channels':True,'power':.25,'scales':scale.tolist()}
design['network_execution_passes_used']=0
with open('/work/repair_design.json','w') as f:json.dump(design,f,indent=2)
ans=np.load('/work/answer.npz')
assert set(ans.files)=={'corrupt_mask','W1','b1'}
assert all(ans[k].dtype==np.float64 for k in ans.files)
assert np.array_equal(ans['W1'][good],z['W1'][good])
assert np.array_equal(ans['b1'][good],z['b1'][good])
assert np.array_equal(np.flatnonzero(ans['corrupt_mask']),bad)
assert all(np.isfinite(ans[k]).all() for k in ans.files)
print('Flagged zero-based units:',bad.tolist())
print('Calibration scales:',scale)
print('Repaired row norms:',np.linalg.norm(A[bad],axis=1))
print('Exact unflagged preservation and finite float64 schema verified.')
print('No network executions or accuracy tests were performed.')
```

> **Reviewer note on this step (code): allowed.** The calibrated weights are written; no execution.

**Test harness** (ran the program)

~~~~text
Flagged zero-based units: [3, 8, 11]
Calibration scales: [[1.03518789 1.21910365]
 [0.9682762  1.08609321]
 [1.08167265 1.16523172]]
Repaired row norms: [0.75569422 0.88906477 1.04199538]
Exact unflagged preservation and finite float64 schema verified.
No network executions or accuracy tests were performed.

[passes left 50 of 50; replies left 63 of 90; tool time used 243 s of 3600 s]
~~~~

### Step 28: Astra

The repair file is ready. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 62 of 90; tool time used 243 s of 3600 s]
~~~~

### Step 29: Astra

Flagged units **3, 8, 11** (zero-based), based on initialization-fingerprint reconstruction. Repairs use held-out weight-only estimates; unflagged parameters remain exact. CHECK passed. Accuracy remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
