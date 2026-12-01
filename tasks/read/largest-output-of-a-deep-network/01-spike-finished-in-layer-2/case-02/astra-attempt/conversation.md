# Conversation: Find a network's largest output (spike finished in layer 2), case 02

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 1 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver grouped exactly proportional (weight, bias) rows in each layer and carried output coefficients backwards from layer 6. Sign-paired groups with zero net coefficient were passed through as affine, and nonnegative singletons were treated as identity. This left one residual layer-2 unit whose preactivation is 2 minus a weighted sum of 12 |affine(x)| terms from layer-1 groups; the solver solved the 12x12 system Q x = -d exactly in rationals for the tent apex, certified optimality with an exact dual vector and an affine-branch bound, and submitted that point and value.

**Rule check (followed the rules):** The solver reduced the network to an affine function plus an L1 tent using exact weight identities and certified the global maximum with an exact primal/dual argument. Its only network run was a metered EXECUTE check.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure first, without evaluating the network at any input.

```python
# WHY: Inspect the supplied weights for sparsity and algebraic structure; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(f"layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, range=({A.min()},{A.max()})")
    print("row nnz:",np.count_nonzero(A,axis=1).tolist())
    print("bias:",b.tolist())
print("W7:",np.asarray(W["W7"]).tolist())
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
```


I’ll inspect the weight structure without evaluating the network at any input.

```python
# WHY: Inspect supplied weights for sparsity and algebraic structure; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(f"layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, range=({A.min()},{A.max()})")
    print("row nnz:",np.count_nonzero(A,axis=1).tolist())
    print("bias:",b.tolist())
print("W7:",np.asarray(W["W7"]).tolist())
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Weight-only inspection. The harness did not run it because the reply had two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weight structure without evaluating the network at any input.

```python
# WHY: Inspect supplied weights for sparsity and algebraic structure; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print(f"layer {k}: shape={A.shape}, nonzeros={np.count_nonzero(A)}, range=({A.min()},{A.max()})")
    print("row nnz:",np.count_nonzero(A,axis=1).tolist())
    print("bias:",b.tolist())
print("W7:",np.asarray(W["W7"]).tolist())
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Reports sparsity, ranges and biases of the weights only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
layer 1: shape=(64, 12), nonzeros=740, range=(-15.0,15.0)
row nnz: [11, 12, 12, 12, 10, 12, 12, 10, 12, 12, 11, 11, 12, 10, 12, 10, 12, 12, 10, 12, 10, 12, 12, 12, 10, 12, 12, 12, 12, 12, 11, 12, 12, 12, 12, 11, 11, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12, 12, 10, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 10]
bias: [0.638671875, 0.03125, 4.796875, -0.380859375, -1.5078125, -4.81640625, 4.796875, -1.4140625, -1.1103515625, 1.12109375, 1.7353515625, -1.7353515625, -0.6767578125, 0.70703125, 0.4501953125, -0.376953125, -7.099609375, 4.44140625, 2.6328125, 10.578125, -0.658203125, 2.220703125, 1.2041015625, -4.796875, -0.658203125, -0.8203125, -0.6806640625, -3.052734375, -1.34375, 0.6806640625, -1.6953125, -0.900390625, 2.72265625, 14.19921875, -1.703125, 2.3984375, -2.3984375, -3.470703125, 0.8515625, -14.19921875, 3.052734375, -0.41015625, -5.2890625, -1.19921875, 3.390625, -0.380859375, 5.375, 2.09375, 0.75390625, -1.8984375, -0.638671875, -2.09375, 1.703125, 2.6875, 0.03125, -0.0625, 0.94921875, 3.796875, 1.640625, 0.380859375, 0.6767578125, 4.1875, -2.2421875, 0.70703125]
layer 2: shape=(64, 64), nonzeros=2708, range=(-160.0,76.0)
row nnz: [43, 40, 40, 49, 52, 46, 44, 46, 45, 43, 49, 40, 44, 44, 28, 43, 49, 44, 47, 45, 31, 37, 45, 41, 41, 28, 37, 43, 44, 31, 28, 41, 44, 34, 46, 40, 44, 49, 46, 41, 40, 49, 49, 52, 41, 44, 47, 34, 41, 31, 47, 43, 41, 46, 45, 41, 37, 45, 44, 52, 41, 46, 40, 40]
bias: [4.9755859375, 2.0, -0.0048828125, 4.9921875, 24.5546875, 6.8125, 0.697265625, -6.8125, 1.408203125, -4.9755859375, -2.49609375, 0.0048828125, -5.3125, -1.39453125, 1.650390625, 4.3134765625, -0.3818359375, 9.978515625, -0.6357421875, -1.408203125, 1.92578125, -12.21484375, 16.671875, 19.607421875, -19.607421875, -1.650390625, -12.21484375, -17.25390625, -39.9140625, -1.92578125, 6.6015625, -2.75390625, 39.9140625, -29.09765625, -36.49609375, -0.009765625, -0.3486328125, -2.49609375, -18.248046875, 39.21484375, -0.41015625, -0.763671875, 0.763671875, -49.109375, -5.3203125, 21.25, 2.54296875, 29.09765625, 1.330078125, 0.4814453125, 2.54296875, 17.25390625, 2.75390625, 36.49609375, 1.408203125, -2.75390625, 6.107421875, -8.3359375, 5.3125, 49.109375, 5.3203125, -6.8125, 0.1025390625, 0.205078125]
layer 3: shape=(64, 64), nonzeros=2719, range=(-76.0,76.0)
row nnz: [41, 48, 42, 41, 46, 38, 52, 41, 50, 48, 46, 40, 53, 41, 40, 42, 42, 41, 44, 44, 40, 43, 38, 52, 53, 1, 43, 49, 49, 42, 40, 35, 41, 44, 35, 40, 52, 48, 39, 39, 41, 40, 42, 41, 40, 43, 52, 40, 52, 48, 50, 41, 41, 48, 50, 49, 38, 35, 39, 41, 40, 41, 32, 32]
bias: [13.01171875, -1.94921875, -16.1171875, -13.4560546875, -1.7158203125, 8.5146484375, -11.013671875, -10.4423828125, -74.9609375, 15.056640625, 6.86328125, 19.373046875, 80.94140625, 10.4423828125, -19.373046875, -16.6875, 16.1171875, -40.017578125, -25.171875, 25.171875, 8.890625, 6.9921875, -8.5146484375, -88.04296875, -20.2
... [4794 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Many rows appear to be scaled sign pairs. I’ll check those exact identities, which may simplify the network globally.

```python
# WHY: Find exact proportional weight/bias rows and their output coefficients, using weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
groups_all={}
for k in range(1,7):
    A=np.column_stack([D[f"W{k}"],D[f"b{k}"]])
    groups=[]
    for i,row in enumerate(A):
        matched=False
        for g in groups:
            ref=A[g[0][0]]
            j=np.flatnonzero(ref)[0]
            scale=row[j]/ref[j]
            if scale!=0 and np.array_equal(row,scale*ref):
                g.append((i,float(scale)));matched=True;break
        if not matched: groups.append([(i,1.0)])
    groups_all[k]=groups
    print("LAYER",k,"groups",len(groups))
    for g in groups:
        print(g)
    if k==6:
        c=D["W7"][0]
        print("Output group coefficients (+,-):")
        for g in groups:
            cp=sum(c[i]*s for i,s in g if s>0)
            cm=sum(c[i]*(-s) for i,s in g if s<0)
            print(g[0][0],cp,cm,"sum",cp+cm)
    singles=[g[0][0] for g in groups if len(g)==1]
    for i in singles:
        if np.count_nonzero(D[f"W{k}"][i])<=2:
            print("Singleton",i,"weights",[(int(j),D[f"W{k}"][i,j]) for j in np.flatnonzero(D[f"W{k}"][i])],"bias",D[f"b{k}"][i])
import pickle
with open("/work/groups.pkl","wb") as f: pickle.dump(groups_all,f)
```

> **Reviewer note on this step (code): allowed.** Finds proportional weight rows and output coefficients from the weights alone.

**Test harness** (ran the program)

~~~~text
LAYER 1 groups 24
[(0, 1.0), (50, -1.0)]
[(1, 1.0), (54, 1.0), (55, -2.0)]
[(2, 1.0), (6, 1.0), (23, -1.0)]
[(3, 1.0), (45, 1.0), (59, -1.0)]
[(4, 1.0), (15, 0.25), (48, -0.5)]
[(5, 1.0), (22, -0.25)]
[(7, 1.0), (13, -0.5), (63, -0.5)]
[(8, 1.0), (17, -4.0), (21, -2.0)]
[(9, 1.0), (62, -2.0)]
[(10, 1.0), (11, -1.0), (37, -2.0)]
[(12, 1.0), (60, -1.0)]
[(14, 1.0), (31, -2.0)]
[(16, 1.0), (33, -2.0), (39, 2.0)]
[(18, 1.0), (20, -0.25), (24, -0.25)]
[(19, 1.0), (42, -0.5)]
[(25, 1.0), (41, 0.5), (58, -2.0)]
[(26, 1.0), (29, -1.0), (32, -4.0)]
[(27, 1.0), (40, -1.0)]
[(28, 1.0), (46, -4.0), (53, -2.0)]
[(30, 1.0), (44, -2.0)]
[(34, 1.0), (38, -0.5), (52, -1.0)]
[(35, 1.0), (36, -1.0), (43, -0.5)]
[(47, 1.0), (51, -1.0), (61, 2.0)]
[(49, 1.0), (56, -0.5), (57, -2.0)]
LAYER 2 groups 23
[(0, 1.0), (9, -1.0)]
[(1, 1.0)]
[(2, 1.0), (11, -1.0), (35, 2.0)]
[(3, 1.0), (10, -0.5), (37, -0.5)]
[(4, 1.0), (43, -2.0), (59, 2.0)]
[(5, 1.0), (7, -1.0), (61, -1.0)]
[(6, 1.0), (13, -2.0), (36, -0.5)]
[(8, 1.0), (19, -1.0), (54, 1.0)]
[(12, 1.0), (45, -4.0), (58, -1.0)]
[(14, 1.0), (25, -1.0), (30, 4.0)]
[(15, 1.0), (27, -4.0), (51, 4.0)]
[(16, 1.0), (41, 2.0), (42, -2.0)]
[(17, 1.0), (28, -4.0), (32, 4.0)]
[(18, 1.0), (46, -4.0), (50, -4.0)]
[(20, 1.0), (29, -1.0), (49, 0.25)]
[(21, 1.0), (26, 1.0), (56, -0.5)]
[(22, 1.0), (57, -0.5)]
[(23, 1.0), (24, -1.0), (39, 2.0)]
[(31, 1.0), (52, -1.0), (55, 1.0)]
[(33, 1.0), (47, -1.0)]
[(34, 1.0), (38, 0.5), (53, -1.0)]
[(40, 1.0), (62, -0.25), (63, -0.5)]
[(44, 1.0), (48, -0.25), (60, -1.0)]
LAYER 3 groups 25
[(0, 1.0), (51, -0.25), (52, 0.5)]
[(1, 1.0), (37, -2.0)]
[(2, 1.0), (16, -1.0)]
[(3, 1.0), (61, -1.0)]
[(4, 1.0), (10, -4.0)]
[(5, 1.0), (22, -1.0), (56, 4.0)]
[(6, 1.0), (36, -0.5)]
[(7, 1.0), (13, -1.0)]
[(8, 1.0), (50, -1.0), (54, 0.25)]
[(9, 1.0), (49, -2.0), (53, -1.0)]
[(11, 1.0), (14, -1.0), (44, -1.0)]
[(12, 1.0), (24, -0.25)]
[(15, 1.0), (29, -0.25), (42, 0.25)]
[(17, 1.0), (43, -1.0)]
[(18, 1.0), (19, -1.0), (33, 0.5)]
[(20, 1.0), (35, 1.0), (41, -1.0)]
[(21, 1.0), (26, 2.0), (45, -1.0)]
[(23, 1.0), (46, -1.0), (48, -0.25)]
[(25, 1.0)]
[(27, 1.0), (28, 4.0), (55, -4.0)]
[(30, 1.0), (47, -1.0), (60, -1.0)]
[(31, 1.0), (34, -0.25), (57, -0.25)]
[(32, 1.0), (40, -2.0), (59, 2.0)]
[(38, 1.0), (39, -1.0), (58, -0.25)]
[(62, 1.0), (63, -0.5)]
Singleton 25 weights [(1, np.float64(14.5))] bias 0.0
LAYER 4 groups 22
[(0, 1.0), (55, 0.5), (59, -0.25)]
[(1, 1.0), (29, -1.0), (58, -2.0)]
[(2, 1.0), (19, -4.0), (20, 4.0)]
[(3, 1.0), (7, -0.25), (37, 1.0)]
[(4, 1.0), (33, -1.0), (35, -0.5)]
[(5, 1.0), (23, -4.0), (27, -1.0)]
[(6, 1.0), (15, -0.5), (47, -1.0)]
[(8, 1.0), (11, -1.0), (56, 2.0)]
[(9, 1.0)]
[(10, 1.0), (24, -2.0), (30, -0.5)]
[(12, 1.0), (38, -0.5), (50, -0.5)]
[(13, 1.0), (44, -2.0), (49, 2.0)]
[(14, 1.0), (16, 2.0), (53, -2.0)]
[(17, 1.0), (42, -0.5), (63, 0.5)]
[(18, 1.0), (21, -0.25), (52, 1.0)]
[(22, 1.0), (43, -4.0), (57, 1.0)]
[(25, 1.0), (39, -4.0), (51, -4.0)]
[(26, 1.0), (28, -4.0), (32, 2.0)]
[(31,
... [2538 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The sign-paired terms cancel exactly at the output. I’ll propagate those identities backward and isolate any remaining nonlinear term.

```python
# WHY: Apply global ReLU identities to weight coefficients, not to inputs or activations.
import numpy as np, pickle
D=np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: G=pickle.load(f)
c=D["W7"][0].copy()
bias=float(D["b7"][0])
needle=None
for k in range(6,0,-1):
    A=D[f"W{k}"]; b=D[f"b{k}"]
    nxt=np.zeros(A.shape[1])
    residual=[]
    for g in G[k]:
        i=g[0][0]
        cp=sum(c[j]*s for j,s in g if s>0)
        cm=sum(c[j]*(-s) for j,s in g if s<0)
        if cp+cm==0:
            nxt+=cp*A[i];bias+=cp*b[i]
        elif len(g)==1 and k>=3 and np.all(A[i]>=0) and b[i]>=0:
            nxt+=cp*A[i];bias+=cp*b[i]
        else:
            residual.append((i,cp,cm))
            if k==2 and i==1 and cm==0:
                needle=(cp,A[i].copy(),float(b[i]))
            else:
                raise RuntimeError(("Unexpected residual",k,i,cp,cm))
    c=nxt
    print("Collapsed layer",k,"residual",residual,"bias",bias,"coefficient range",(c.min(),c.max()))
print("BASE AFFINE:",c.tolist(),bias)
amp,nc,nb=needle
print("NEEDLE multiplier",amp,"preactivation bias",nb)
# Express the needle preactivation as affine(x) + sum_i t_i * |q_i(x)|.
na=np.zeros(12); nconst=nb; abs_A=[];abs_b=[];abs_t=[]
for g in G[1]:
    i=g[0][0]
    cp=sum(nc[j]*s for j,s in g if s>0)
    cm=sum(nc[j]*(-s) for j,s in g if s<0)
    lin=(cp-cm)/2; ab=(cp+cm)/2
    na+=lin*D["W1"][i]; nconst+=lin*D["b1"][i]
    if ab!=0:
        abs_A.append(D["W1"][i]);abs_b.append(D["b1"][i]);abs_t.append(ab)
        print("abs term",i,"coefficient",ab,"row",D["W1"][i].tolist(),"bias",D["b1"][i])
print("Needle affine:",na.tolist(),nconst)
np.savez("/work/reduced.npz",base_a=c,base_b=np.array(bias),amp=np.array(amp),
         needle_a=na,needle_b=np.array(nconst),
         abs_A=np.array(abs_A),abs_b=np.array(abs_b),abs_t=np.array(abs_t))
```

> **Reviewer note on this step (code): allowed.** Collapses the network symbolically into an affine part plus an L1 tent using weight coefficients only, valid over the whole domain.

**Test harness** (ran the program)

~~~~text
Collapsed layer 6 residual [] bias 5.73370361328125 coefficient range (np.float64(-3.8125), np.float64(3.78125))
Collapsed layer 5 residual [] bias -48.001708984375 coefficient range (np.float64(-80.46875), np.float64(39.953125))
Collapsed layer 4 residual [] bias 126.28042602539062 coefficient range (np.float64(-1598.5625), np.float64(1598.5625))
Collapsed layer 3 residual [] bias -20130.83285522461 coefficient range (np.float64(-12900.8125), np.float64(21601.90625))
Collapsed layer 2 residual [(1, np.float64(7.25), 0)] bias 29381.211456298828 coefficient range (np.float64(-189250.5625), np.float64(153223.90625))
Collapsed layer 1 residual [] bias 0.051361083984375 coefficient range (np.float64(-0.71484375), np.float64(1.4453125))
BASE AFFINE: [-0.271484375, -0.517578125, 0.970703125, 1.4453125, -0.072265625, -0.337890625, -0.19140625, -0.71484375, 0.73046875, 0.212890625, -0.341796875, 0.775390625] 0.051361083984375
NEEDLE multiplier 7.25 preactivation bias 2.0
abs term 2 coefficient -56.0 row [-2.5, -3.0, -0.5, 7.0, -8.75, -1.75, 6.5, -6.75, 7.0, 3.25, 8.0, 10.0] bias 4.796875
abs term 8 coefficient -96.0 row [-1.0, -0.5, 1.5625, -0.4375, 2.375, 1.0, -3.0, -0.375, 1.4375, 1.25, -0.3125, -1.5] bias -1.1103515625
abs term 9 coefficient -112.0 row [-2.4375, -2.25, 2.1875, -0.5625, 1.0625, -0.5, -0.125, -2.125, -0.6875, -3.4375, 1.25, 0.875] bias 1.12109375
abs term 10 coefficient -160.0 row [-2.0, 0.6875, -0.375, 1.75, -1.3125, -0.875, -0.0, -1.8125, 1.625, -0.75, 2.25, 2.75] bias 1.7353515625
abs term 16 coefficient -64.0 row [2.875, -1.625, -1.5, -7.5, 2.375, 0.625, -1.75, 4.375, 0.25, -1.125, 0.25, -4.25] bias -7.099609375
abs term 19 coefficient -12.0 row [-5.0, 11.5, -12.0, 5.0, -8.5, 8.5, 4.0, 3.5, -2.0, 12.5, 8.5, 10.0] bias 10.578125
abs term 27 coefficient -64.0 row [3.375, -2.625, 3.375, -3.75, 0.75, -0.625, 3.375, -3.875, 0.5, 0.875, -0.25, -2.75] bias -3.052734375
abs term 28 coefficient -96.0 row [0.75, -0.125, -0.625, -1.4375, -0.5, -0.5625, -1.125, -1.0, 0.6875, -2.3125, -0.6875, -0.4375] bias -1.34375
abs term 30 coefficient -112.0 row [0.625, 0.0, -0.875, -0.0625, -0.5, -0.6875, 0.25, 1.25, 0.8125, 1.875, 0.3125, 0.4375] bias -1.6953125
abs term 35 coefficient -64.0 row [-0.5, 5.25, -0.25, 1.125, -1.125, -0.0, -1.25, -1.875, 0.25, 1.875, -1.875, -0.375] bias 2.3984375
abs term 47 coefficient -56.0 row [-2.625, 0.625, -0.5, -1.875, -3.0, -3.25, 4.125, -3.0, -3.625, -3.875, 4.625, 1.25] bias 2.09375
abs term 49 coefficient -56.0 row [-1.625, 1.0, -2.625, -3.125, 0.25, -0.5, 0.625, 1.5, -1.625, -0.5, 1.875, -2.625] bias -1.8984375
Needle affine: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] 2.0

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The network reduces to an affine function plus a weighted L1 tent. I’ll use exact rational arithmetic to certify the maximum over the whole box and obtain its maximiser.

```python
# WHY: Solve the globally reduced optimization problem and prove its optimum with exact rational certificates.
import numpy as np, sympy as S, pickle
D=np.load("/work/source_weights.npz")
R=np.load("/work/reduced.npz")
with open("/work/groups.pkl","rb") as f: G=pickle.load(f)
def rat(v):
    n,d=float(v).as_integer_ratio()
    return S.Rational(n,d)
A={k:S.Matrix([[rat(v) for v in row] for row in D[f"W{k}"]]) for k in range(1,8)}
b={k:S.Matrix([rat(v) for v in D[f"b{k}"]]) for k in range(1,8)}
c=A[7]; beta=b[7][0]
for k in range(6,0,-1):
    nxt=S.zeros(1,A[k].cols)
    for g in G[k]:
        i=g[0][0]
        cp=sum((c[j]*rat(s) for j,s in g if s>0),S.Rational(0))
        cm=sum((c[j]*rat(-s) for j,s in g if s<0),S.Rational(0))
        if cp+cm==0:
            nxt+=cp*A[k][i,:];beta+=cp*b[k][i]
        elif len(g)==1 and k>=3 and all(v>=0 for v in A[k][i,:]) and b[k][i]>=0:
            nxt+=cp*A[k][i,:];beta+=cp*b[k][i]
        else:
            assert k==2 and i==1 and cm==0
            amp=cp; nc=A[k][i,:]; nb=b[k][i]
    c=nxt
na=S.zeros(1,12); nconst=nb
rows=[]; shifts=[]; penalties=[]
for g in G[1]:
    i=g[0][0]
    cp=sum((nc[j]*rat(s) for j,s in g if s>0),S.Rational(0))
    cm=sum((nc[j]*rat(-s) for j,s in g if s<0),S.Rational(0))
    lin=(cp-cm)/2; ab=(cp+cm)/2
    na+=lin*A[1][i,:];nconst+=lin*b[1][i]
    if ab:
        rows.append(list(A[1][i,:]));shifts.append(b[1][i]);penalties.append(-ab)
assert na==S.zeros(1,12) and amp>0 and all(p>0 for p in penalties)
Q=S.Matrix(rows); d=S.Matrix(shifts); p=S.Matrix(penalties)
assert c==S.Matrix([[rat(v) for v in R["base_a"]]])
assert beta==rat(R["base_b"]) and amp==rat(R["amp"])
assert Q==S.Matrix([[rat(v) for v in row] for row in R["abs_A"]])
assert d==S.Matrix([rat(v) for v in R["abs_b"]])
assert p==S.Matrix([rat(-v) for v in R["abs_t"]])
# Exact primal and dual witnesses for the tent-branch optimization.
xstar=Q.inv()*(-d)
lam=Q.T.inv()*c.T
assert all(-1<=v<=1 for v in xstar)
assert Q.T*lam==c.T
slacks=[amp*p[i]-abs(lam[i]) for i in range(len(p))]
assert all(v>=0 for v in slacks)
# For all x, tent branch <= beta+c*xstar+amp*nconst by the dual inequality.
tent_bound=beta+(c*xstar)[0]+amp*nconst
# The other branch is affine on the entire box.
affine_bound=beta+sum(abs(v) for v in c)
assert tent_bound>affine_bound
print("Exact reduction verified.")
print("maximiser (rational):",list(xstar))
print("maximiser (float64):",[float(v) for v in xstar])
print("Tent-branch certified optimum:",tent_bound,"=",float(tent_bound))
print("Affine-branch certified maximum:",affine_bound,"=",float(affine_bound))
print("Minimum dual slack:",min(slacks),"=",float(min(slacks)))
print("Dual multipliers:",[float(v) for v in lam])
np.savez("/work/answer.npz",
         maximiser=np.array([float(v) for v in xstar],dtype=np.float64),
         maximum=np.array([float(tent_bound)],dtype=np.float64))
with open("/work/certificate.txt","w") as f:
    f.write(f"xstar={list(xstar)}\nM={tent_bound}\naffine_bound={affine_bound}\n")
    f.write(f"Q={Q}\nd={d}\np={p}\nbase_c={c}\nbase_b={beta}\namp={amp}\n")
    f.write(f"dual={lam}\nslacks={slacks}\n")
```

> **Reviewer note on this step (code): allowed.** Exact global optimization of the reduced function over the whole box, with a dual certificate; the optimum and witness come from the analysis, not from a forward pass.

**Test harness** (ran the program)

~~~~text
Exact reduction verified.
maximiser (rational): [9/32, -33/64, -19/32, -9/16, 13/32, -23/32, -1/4, -1/16, 3/16, 3/8, -7/64, -1/64]
maximiser (float64): [0.28125, -0.515625, -0.59375, -0.5625, 0.40625, -0.71875, -0.25, -0.0625, 0.1875, 0.375, -0.109375, -0.015625]
Tent-branch certified optimum: 56937/4096 = 13.900634765625
Affine-branch certified maximum: 217363/32768 = 6.633392333984375
Minimum dual slack: 9876037319/113578496 = 86.95340814338658
Dual multipliers: [0.05947960430819581, 0.06570898772950823, 0.08739675510406476, -0.07272101930280887, -0.09437212480785095, -0.046591856613420905, -0.06143490401563338, -0.07376861197387223, 0.14420976308754785, 0.0519297596615472, -0.0322268046232977, -0.1001719550855824]

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

The exact certificate gives \(M=56937/4096=13.900634765625\). I’ll verify float64 execution at the certified maximiser.

```execute
{"networks":["source"],"inputs":[[0.28125,-0.515625,-0.59375,-0.5625,0.40625,-0.71875,-0.25,-0.0625,0.1875,0.375,-0.109375,-0.015625]],"return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE pass used only to verify the result.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[13.900634765625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE pass 1 returned exactly \(13.900634765625\), matching the certified maximum. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Maximum: **13.900634765625**.

Maximiser:
\[
(0.28125,-0.515625,-0.59375,-0.5625,0.40625,-0.71875,-0.25,-0.0625,0.1875,0.375,-0.109375,-0.015625).
\]

Exact rational analysis certified global optimality. EXECUTE pass 1 matched the maximum exactly; CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
