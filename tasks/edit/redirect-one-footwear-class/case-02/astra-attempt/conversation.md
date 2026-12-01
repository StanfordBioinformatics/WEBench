# Conversation: Redirect one footwear class and preserve the others, case 02

| | |
|---|---|
| Task | [Redirect one footwear class and preserve the others](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 62 |
| Test runs used | 50 of 50 |
| Thinking time | 41 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver drew by hand a pixel-space spatial template: the W1-energy-weighted upper-right 'shaft' region minus the upper-left/central region, in four variants. It mapped these templates to h1-space detector vectors with a norm-balanced ridge decoder (A A^T + reg)^{-1} A p, normalized them by weight alignment and gave them bias -0.30. It then replaced rows 26 and 114 of [W2|b2] (low-output-norm neurons with positive Sneaker weight) with these detectors scaled by 24/(W3[7,i]-W3[5,i]), a rank-2 edit, and picked this design from six candidates it had fixed in advance by comparing them on probes and practice images.

**Rule check (followed the rules):** All code is weight-only analysis, candidate construction before any EXECUTE pass, analysis of pass results, or full-domain interval bounds. The final answer is a prebuilt candidate selected without refitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for footwear-related features and design the edit from those weights alone. I won’t compute input activations outside EXECUTE.

```python
# WHY: Inspect supplied arrays and output-layer feature associations without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
a=np.asarray(W["W3"])
print("b3",W["b3"])
print("edit_spec",W["edit_spec"])
for c in (5,7,9):
    ix=np.argsort(a[c]-np.max(np.delete(a,c,axis=0),axis=0))[-20:][::-1]
    print("class",c,"top distinctive h2")
    for j in ix: print(int(j), np.round(a[:,j],3))
```


?

> **Reviewer note on this step (code): allowed.** This block only inspects W3 columns and array statistics; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'edit_spec', 'sub_onehot', 'keep_onehot', 'target_onehot', 'merged_onehot']
W1 (128, 784) float64 range (np.float64(-0.6336672902107239), np.float64(0.3322502374649048)) norm 17.451176897896968
b1 (128,) float64 range (np.float64(-0.07240941375494003), np.float64(0.07149217277765274)) norm 0.3233833627574575
W2 (128, 128) float64 range (np.float64(-0.3366212844848633), np.float64(0.31001096963882446)) norm 9.937350874829201
b2 (128,) float64 range (np.float64(-0.09967556595802307), np.float64(0.13549254834651947)) norm 0.6447395640965952
W3 (10, 128) float64 range (np.float64(-0.5422672033309937), np.float64(0.21967080235481262)) norm 3.7989430574229437
b3 (10,) float64 range (np.float64(-0.036783333867788315), np.float64(0.1713247299194336)) norm 0.24245972560308218
edit_spec (5,) float64 range (np.float64(5.0), np.float64(9.0)) norm 16.15549442140351
sub_onehot (10,) float64 range (np.float64(0.0), np.float64(1.0)) norm 1.0
keep_onehot (10,) float64 range (np.float64(0.0), np.float64(1.0)) norm 1.0
target_onehot (10,) float64 range (np.float64(0.0), np.float64(1.0)) norm 1.0
merged_onehot (10,) float64 range (np.float64(0.0), np.float64(1.0)) norm 1.4142135623730951
b3 [-0.03678333  0.06633937  0.04673351  0.08575992 -0.01922877  0.05727038
  0.07301902  0.06814811  0.17132473 -0.02272133]
edit_spec [9. 5. 7. 5. 9.]
class 5 top distinctive h2
89 [-0.052 -0.081 -0.101 -0.124  0.021  0.108 -0.199 -0.062 -0.177 -0.066]
19 [ 0.075 -0.044 -0.036 -0.208  0.041  0.135 -0.109 -0.077 -0.199 -0.124]
92 [ 0.123  0.058  0.081 -0.072  0.048  0.179  0.104 -0.289 -0.12  -0.081]
95 [-0.003  0.027  0.014  0.055 -0.028  0.133  0.    -0.226  0.089 -0.136]
35 [-0.003 -0.168  0.09  -0.05   0.047  0.134 -0.027 -0.185 -0.001 -0.1  ]
3 [-0.072 -0.036  0.069 -0.232 -0.091  0.113  0.046  0.06  -0.08   0.008]
52 [-0.024  0.075 -0.179 -0.135 -0.112  0.103 -0.237 -0.016  0.073 -0.055]
2 [-0.14   0.033  0.075 -0.009  0.062  0.102 -0.084  0.062 -0.009 -0.071]
88 [ 0.037 -0.111 -0.104  0.031 -0.08   0.058 -0.054  0.011 -0.112 -0.004]
58 [ 0.024 -0.106  0.019  0.017  0.06   0.107 -0.027  0.088 -0.224 -0.011]
126 [ 0.079 -0.174  0.003 -0.167  0.115  0.127 -0.097 -0.046 -0.213  0.052]
4 [-0.156  0.045  0.043  0.013  0.039  0.066 -0.078  0.04   0.055 -0.052]
99 [-0.066 -0.264 -0.177 -0.205 -0.124  0.015 -0.101  0.007 -0.113 -0.081]
74 [ 0.035 -0.089  0.051  0.085 -0.006  0.087  0.079 -0.126  0.049 -0.033]
73 [ 0.081 -0.128 -0.05  -0.168  0.033  0.081  0.004 -0.056  0.039 -0.05 ]
87 [-0.037 -0.19  -0.037 -0.059  0.069  0.068 -0.056  0.065  0.061 -0.105]
28 [-0.022  0.108 -0.132  0.088  0.082  0.106 -0.125  0.001 -0.205 -0.002]
36 [ 0.042 -0.046  0.063 -0.039 -0.083  0.063  0.069  0.003 -0.138 -0.048]
82 [-0.086 -0.208 -0.055 -0.149 -0.131  0.078 -0.126  0.085  0.002 -0.183]
113 [-0.069  0.039 -0.125 -0.235  0.002  0.088  0.077  0.096 -0.11  -0.015]
class 7 top distinctive h2
111 [-0.012 -0.053 -0.106 -0.012 -0.218 -0.093 -0.158  
... [3055 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll compare weight-derived receptive-field maps for merged-footwear and Sneaker features. These are matrix products, not evaluations on images.

```python
# WHY: Inspect spatial structure in weight-only backprojections to identify potential boot-selective features.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
def show(m):
    m=m.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.9)
    chars=" .:-=+*#%@"
    q=np.clip(np.floor((m/s+1)*4.5),0,9).astype(int)
    for r in q: print("".join(chars[i] for i in r))
P=B@A
for j in [89,19,92,95,35,3,52,2,58,126,74,73,111,55,51,32]:
    print("\nh2",j,"row norm",round(np.linalg.norm(B[j]),2),"bias",round(z["b2"][j],3),
          "5,7",np.round(C[[5,7],j],2))
    show(P[j])
print("\nH1 association W3 W2: class5 minus class7 top")
d=(C[5]-C[7])@B
for j in np.argsort(d)[-16:][::-1]:
    print("\nh1",j,"association",round(d[j],3),"norm",round(np.linalg.norm(A[j]),2))
    show(A[j])
np.save("/work/backprojections.npy",P)
```

> **Reviewer note on this step (code): allowed.** These are weight products shown as maps, with no forward pass on any input.

**Test harness** (ran the program)

~~~~text

h2 89 row norm 1.01 bias -0.08 5,7 [ 0.11 -0.06]
+=*#-    .=#++
+**#+=.:..++*+
+=:+-..: .#=*+
=: .: :*= +-*%
=  .:=%@=+@:+#
-: +-:*++*%:=#
=::%--**:=--=.
= @+= +--%++*=
:=@*= *=-=*+#*
=#+*::=+=.+=@-
.=-=--#+  ++@-
--:+*=#=  *#@*
-==*==*+  -@==
==== =+=- :*--

h2 19 row norm 0.91 bias -0.009 5,7 [ 0.14 -0.08]
**+::-  -=+*##
**=: -=*:.-###
+==::.-: .*#@*
+--:  :*: +%@%
=.   -#% .++#*
: .=* --=#%===
- -#--.::-=-. 
* @%=:=-*#+-.:
-:@@=.+-=+++-+
++++-=-:- .=#-
-=+-+*#-  -*%-
=-==+##-  :@@*
+++=**+=.  #**
#+%#**. :-=@++

h2 92 row norm 0.92 bias -0.012 5,7 [ 0.18 -0.29]
+*++@%  =%*.=+
+*##@-: =+*%--
=#+ = -. =.==:
-%#-+.-=-*+-+:
.%**@::.:-*#+ 
:##*@+#:.-+#: 
.+#+%*%#=  .  
:*@+::*@@+ =*=
:#@.-=:=+- =%:
.*- ==-.:-:=%=
+#- +:-:=#=:-=
*#-:-.=-*++:-#
++:-::-.-:*.+%
**:   ##+---@#

h2 95 row norm 0.79 bias -0.074 5,7 [ 0.13 -0.23]
*+*#@%  #@@%++
+++%%-:.-##=*+
+-==++:-*=+=++
+: :+=+:*#+.=+
=  .:+@- =+:--
:  --@@-  -  .
=. +-*#@+.:   
#:+=:.%@@%..:=
+=%-+:=+++--:=
-:+--.-.:::-::
=:+:+-=:-: =--
+.+.%+*+---***
=-*=#**#-- *=+
+=+=%%+=+--*-+

h2 35 row norm 0.88 bias -0.007 5,7 [ 0.13 -0.19]
++=::*+*%= =+*
*+:  -=@-. :=*
+-..=*+*=-=:=*
+:=+ -=#. ++=*
=.-- +**  -::+
---#+ :=+*#=*=
::*@+-.:+=#+=.
+.%@*++-=*%= -
: #@#+*=-*@-:+
=-=%**+=-:=+==
-:=*=**+  *%+-
--+= *=-  =@*=
+++:=+-+-=-%*=
++#-+=   *+@++

h2 3 row norm 0.86 bias 0.075 5,7 [0.11 0.06]
++=-*. .:=.-=*
++*@+=-:= +#==
-++%-- :--%*+:
-:-#  .#: @#+=
.  *.:=%-=@::-
 : *: +++=@---
   %...:+:*-..
. *#* :-=#%-  
 :%@=:-==*#+--
-++*+-:-+.**@-
:+=---=-  **@:
=-===-+-  +##+
--:+@=**.-+#+*
+-:: =%%+**+++

h2 52 row norm 0.97 bias 0.079 5,7 [ 0.1  -0.02]
--++      .*+-
==-.-.   : .*+
+= :-:. : - *#
*-  ::: . -:#@
*-   =*=  +-#%
*=-*.--.::+:+@
%=*%:+-+:+=-:=
%.@#==*:-#+=-+
=-#%=.+=-*#=+#
*+=%--*#==*+*+
==++==#*  *#%+
=*+===++  *%@+
+%#=-+*%::-%#+
=***=%#*-.:*--

h2 2 row norm 0.82 bias -0.026 5,7 [0.1  0.06]
++:: +%@@*-=-+
*-.  ==@=+ .:*
*:: -%*+#=-:-+
=:=. --== -+**
= :  ==*:  =+=
: .:.:.+==.:+-
::-#=-:=----- 
#=##*=+:==*:-=
%**#+--:=+@-.#
*+*%#*====+=.=
--+**+*:..+##+
=++-+#=: :=*@+
***-**-- =+=@+
+*#+@-   #%@++

h2 58 row norm 0.92 bias 0.008 5,7 [0.11 0.09]
**=-=+  =*++##
#*== :*#= =%#*
+=- .:-+:.+%%*
+.    .#+.=%@#
-     -%+-=-*+
    - :**#*+**
   ==-:-:*=+*-
+.*+*:--=@#=-.
==#*+.===#*::=
-=+-+=-++-=-==
.=*-#*#+.:*+*:
-.+*#**:  =%*=
=-*+#+=+  =%+=
+=#*--.. :+@=+

h2 126 row norm 0.93 bias -0.04 5,7 [ 0.13 -0.05]
*++=:-  .+=***
**= :-=%-: =*#
+=:.-+*#=-*+#*
+-:  :-#+ :#%#
=:   :+%  .-*#
-::-- .:-##*@#
=-=+--:..==#*-
+.%+=-=.:##++=
=:%%*:*-:+#-+*
+=+*=:--::.-+=
=-==+=*=  =*#-
==++=++-  -@@+
+*%*+=:+..-@#*
*+@*=:   :-@++

h2 74 row norm 0.77 bias 0.027 5,7 [ 0.09 -0.13]
-:+*#:  .:-+=-
==*@@+=.-=##+=
-++++: :.:=+*=
-: :*.:-::*-**
-. -*-%+:*@ -=
==.*-=*==-#  =
+::#-.-=+=+...
: ++: =:-%+::.
 .*%+ =--%#.=:
:++#:-+-*:*=@ 
-+=*=*#=  +:@.
-:.**+#=  #=@+
:=-%**#*--*+--
--:= *@@=:-:::

h2 73 row norm 0.76 bias 0.066 5,7 [ 0.08 -0.06]
==:.  -+..:-+=
=+=:.-**+.-%%=
=++. .*=..:@@+
+*+. .-=. :@@%
=*#.- =#  +#@#
==#=#  :.@%#+*
*-
... [5201 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Some merged-footwear features have quite different spatial weight patterns. I’ll examine those groups and look for a boot-associated direction that could be added to Sneaker-favoring neurons.

```python
# WHY: Cluster second-layer weight rows and inspect their learned first-layer connections; no inputs are evaluated.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
ix=np.where((C[5]>.05)&(C[5]-C[7]>.05))[0]
L=linkage(B[ix],method="ward")
lab=fcluster(L,3,criterion="maxclust")
def show(m):
    m=gaussian_filter(m.reshape(28,28),.8)
    m=m.reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.92)
    chars=" .:-=+*#%@"
    for r in np.clip(np.floor((m/s+1)*4.5),0,9).astype(int):
        print("".join(chars[i] for i in r))
for g in sorted(set(lab)):
    js=ix[lab==g]; b=B[js].mean(0)
    print("\nGROUP",g,js,"5weights",np.round(C[5,js],3))
    print("signed backprojection");show(b@A)
    print("positive-coupling backprojection");show(np.maximum(b,0)@A)
    print("strong positive h1",[(int(j),round(b[j],3)) for j in np.argsort(b)[-15:][::-1]])
    print("strong negative h1",[(int(j),round(b[j],3)) for j in np.argsort(b)[:10]])
print("\nSelected row statistics")
for j in [111,55,51,32,71,47,81,114,26,37,15,27,121,89,19,92,95,35,3,52,2,58,126,74,73]:
    print(j,"norm",round(np.linalg.norm(B[j]),3),"sum",round(B[j].sum(),3),
          "pos",round(np.maximum(B[j],0).sum(),3),"b",round(z["b2"][j],3))
np.savez("/work/weight_groups.npz",indices=ix,groups=lab)
```

> **Reviewer note on this step (code): allowed.** Rows of W2 are clustered and back-projected through W1, using weights only.

**Test harness** (ran the program)

~~~~text

GROUP 1 [ 3 36 60 67 92] 5weights [0.113 0.063 0.107 0.089 0.179]
signed backprojection
==+++.    .-==
=+%@*-: :.#%=-
-++#-  . :##+-
:--+: .+..%*+=
.::#*:=#=*@+==
.-:*=.===+@+--
 .=#-.:-==+=: 
 .%%- .=+**+- 
 =@%-.-++++**:
:##=---==:=*@-
-#+:--==  +#@-
==-==-+=  **#*
-::===#*:.++++
=-:  :@@*.====
positive-coupling backprojection
+++=-:--:.:==+
+***::::. =#+=
=++=.     =%#=
-===   -  +%#*
:--+- := .#+++
:--*= ...-*-:=
::-#=   .:=:..
-:#%=   -++-::
.+%%=.  :-==+=
-##+=-. : -*@=
=#*--=-   =*@+
++=-+=+.  +*%#
++-=**#=::+++*
++-. +@@*-=-++
strong positive h1 [(116, np.float64(0.1)), (69, np.float64(0.096)), (74, np.float64(0.092)), (32, np.float64(0.084)), (89, np.float64(0.083)), (56, np.float64(0.08)), (120, np.float64(0.074)), (15, np.float64(0.061)), (61, np.float64(0.06)), (13, np.float64(0.057)), (117, np.float64(0.056)), (88, np.float64(0.051)), (48, np.float64(0.05)), (77, np.float64(0.049)), (42, np.float64(0.048))]
strong negative h1 [(39, np.float64(-0.111)), (124, np.float64(-0.1)), (59, np.float64(-0.095)), (16, np.float64(-0.091)), (34, np.float64(-0.085)), (25, np.float64(-0.08)), (11, np.float64(-0.079)), (106, np.float64(-0.076)), (100, np.float64(-0.071)), (75, np.float64(-0.07))]

GROUP 2 [ 7  9 28 39 76 84 95] 5weights [0.072 0.051 0.106 0.076 0.101 0.09  0.133]
signed backprojection
*+#%*#=.**#%#*
*++++==+=++=**
*-.-=++++-=-+#
+.  :+*+=:-:*%
-    -%%..+:+*
:    :#%-.=..-
- .= :*%=:-.  
#-*= .**+*=:.=
++%*:.*+-+*-=*
-*%#-:+-.:==*=
-=++-=*.  :=%+
=::-+*+:  -+@#
=--=+*#+..-+*+
++--+#*+-.:-=+
positive-coupling backprojection
#***=+=-***#*#
#*+==-=+-++*##
*+-::====:-*%#
*-.  :==: :*@@
=:    ++  -=##
-  .  :-  -::-
=.:=..:=:.:   
*:*+  --=*-..=
++%#-.-:-=+-+*
=*#*---.  :+%=
=++=-==   .+@+
+=-:+*+.  :*@%
**==***=.:-=##
*#=-***=-::-*#
strong positive h1 [(60, np.float64(0.1)), (109, np.float64(0.094)), (34, np.float64(0.086)), (95, np.float64(0.082)), (96, np.float64(0.073)), (89, np.float64(0.067)), (83, np.float64(0.064)), (19, np.float64(0.058)), (13, np.float64(0.057)), (101, np.float64(0.054)), (124, np.float64(0.053)), (110, np.float64(0.052)), (84, np.float64(0.052)), (29, np.float64(0.048)), (65, np.float64(0.046))]
strong negative h1 [(99, np.float64(-0.151)), (74, np.float64(-0.151)), (17, np.float64(-0.097)), (7, np.float64(-0.084)), (32, np.float64(-0.081)), (31, np.float64(-0.078)), (100, np.float64(-0.077)), (26, np.float64(-0.068)), (107, np.float64(-0.057)), (82, np.float64(-0.055))]

GROUP 3 [ 19  35  52  59  68  73  74  89  96  97 126] 5weights [0.135 0.134 0.103 0.069 0.07  0.081 0.087 0.108 0.079 0.085 0.127]
signed backprojection
===-      :+++
++-:.:.:. .+#*
+=::::::  =+%#
+-.. .==. -*@@
=:   -**.:+=#@
=::=-.:--*#=+#
+:+#-:::-++=::
+.%@=--.:**=:-
::%@+:=--+#==*
-=*#==+=::==#=
-=+*+*%=  +#@=
-=+**##-  +@@*
=*##**+= .=%*=
=+##**=. .=%=-
positive-coupling backprojection
+==:  :-:.:=++
++-. :--: :*#*
++-:.:-:  -#@#
+=-. .-=  :%@@
+=-. :=+  -+#%
+-=+-  ..-*=-*
+-+#-.  .-=-.:
+.#%-.. .++-:-
:-%@=.: :=+=+*
-+*#==-...-+%=
=
... [1902 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use a regularized weight inverse to make the spatial maps easier to interpret. This remains a weight-only calculation; it does not evaluate candidate images.

```python
# WHY: Decorrelate learned receptive fields using least squares between weight tensors, and inspect footwear feature structure.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
g=np.load("/work/weight_groups.npz")
D=A.T@np.linalg.inv(A@A.T+0.3*np.eye(128))
def show(m):
    m=gaussian_filter(m.reshape(28,28),.65)
    m=m.reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.92)
    chars=" .:-=+*#%@"
    for r in np.clip(np.floor((m/s+1)*4.5),0,9).astype(int):
        print("".join(chars[i] for i in r))
for grp in (1,2,3):
    rows=g["indices"][g["groups"]==grp]
    b=B[rows].mean(0)
    print("\nGROUP",grp,"dual signed");show(D@b)
    print("dual positive");show(D@np.maximum(b,0))
print("\nSneaker dual signed");show(D@(C[7]@B))
print("\nMerged dual signed");show(D@(C[5]@B))
for j in [32,74,116,56,120,60,61,126,95,18,23,31,109,34,96]:
    print("\nh1",j);show(A[j])
print("\nGroups cosine")
M=np.array([B[g["indices"][g["groups"]==grp]].mean(0) for grp in (1,2,3)])
print(M@M.T/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)))
print("class alignments",np.round((C@B)@M.T,3))
```

> **Reviewer note on this step (code): allowed.** A regularized pseudo-inverse of W1 is applied to weight-derived vectors; no behavior is involved.

**Test harness** (ran the program)

~~~~text

GROUP 1 dual signed
=.*==  +.+:==*
+=#+:-  = .*:-
-*+::: -=-%%+=
.+*#-..%- %+=:
 ==%+++%*=@%.+
.=:+ -==+-=+.:
- -%.-=+#-==  
: *@+. *@#%+=-
::*+=-.*@* :+.
-+-=*. :%-+-*=
:%*:#  -=:*+-:
++*.- .+: ==-*
- .=%*%+:.%==+
*..   %@: * =-
dual positive
=+#++:.=-*-.-#
+*#  .::-.:=:=
-*+:.:.-=.*#-+
.+=+:. =: @#-+
:=*%+:.=--+*=+
+--*-.   :-= =
+: *=:  : -  :
+..**   ++*:=+
-+-++.  .---*=
:+++*+ .- *#%=
:+*--  .: ====
+=* =.=.  :-:=
*- =%*%=  %-##
+*=  :#*-=:.%+

GROUP 2 dual signed
*.:%=%%:=#@@#+
*  *: ##-=+:=-
# .-=+*++:=-:-
*. =-+-.--:.=+
-. ::-+. :: ++
:-.--==##=* ==
+*:=..@@%-:.:.
%##  .@++#-=:*
=%+---%*:=.--=
.=*==:*: ==:+ 
:-=###+  :: *-
.  :*#::. .-*=
 :. =#+#=  -  
-+: +*=+. =+.=
dual positive
+=-+-*#-+#@+=#
#=:=: **.*%=-*
%*+-=*++%::+=+
%=====- :.-==%
*-=- .-- -:=#*
*.:.-- .:+==..
#+=+*.=#-:   :
+:+.  + -*..=#
+*#-=::  =**%%
:-*:.:=:  =+@+
=-=: ++.   .%=
::. -*=:   -@+
+*==*+*#. -=+-
+@+-*=:= ..-**

GROUP 3 dual signed
- :: .  -:.-*-
++:.=+ +  --%+
+=:=..-: .%-**
-.--.  ...:.=*
.-* :**.=-: -%
*+%*=-:-@@*::=
*-#%-=--*%=+= 
- #=:+* =@#%@+
. +**#@--%#:%+
*-.++:++=:- ++
-:-*#*#= .:.#-
 . ====-. --@=
:+*+=*+*.: +==
+**+-#-  =.@=.
dual positive
*::.:-  *++.=+
*+: .-==..=+++
+*:----:: =+**
+---=.  . .-+#
==%-=--::  .:*
%+##+=  **++ :
*++*-:  :*-+::
. +=  .  #+#@*
 :-+=:=  ***@+
==:=::::: -*@+
+-==:=+:  :-%*
 :.===-.  =*@%
=+=**==- --++#
+*++++:..+ +*+

Sneaker dual signed
+##+ .-= .@*-+
+*=#:-. :=+==#
+=-+*=--##-=:*
::. :=-:*=:%**
*  :: .-@*-@@#
-  :. +++=.=#*
 ::#:=====-:*@
@*--#+--%%=++*
@+..:--:%*+*=@
%%*-+#++*%%**@
-*+.::.:*+#+*#
#%#**=+=*-:-::
+--:=--=-*+-*:
=--#@*-.#%*=-+

Merged dual signed
*-#+  .  +@+=+
%@-+. . .:==*%
#*:-+- :*==+-#
=:: .:  =-:+*#
-:-. ::.-*=#@@
+ .:. -+%%+***
=-+% =*+*+-*+-
@:#+-+#.%@*#%*
@:-=--# +#==#%
++-.-+=:-==-%%
-+- :-: .:  @=
++=+===-+  -%=
=+=:-+*#-. +%:
+%=+=+= :+:%#=

h1 32
+=:   @@#  -++
-=+* +%%# #@#=
=*@@ -++= #@@=
+#@% =+=- #@@*
+*%%-..:..@@*+
=-++*::-.=#*:=
=.:-+-..:+*=:=
-:.:-- -++=::=
:==::+:=#= ===
:=- :*--*= =*-
++- -*::=-.-++
=-.:**-:==: :=
=: :*+-:=*+  -
=:.-==***** .=

h1 74
==-=+   .%+. -
-+++#-::+#++ .
:%%==*+=++-+: 
.%%===:=-=+=: 
.@%*=:.::.-=- 
:@#*-:. ..:*+ 
 #*+=:: .:==+:
.%+++:.:-:=+*:
=%+=+-.:-++*%-
*%==#*==+*++%+
*%-:+::-#%+:@+
*% .-..-**+ ##
*% :-::-++* @@
+* .--==*%# @%

h1 116
:-=-#@*%@%--:-
---.-*  .-:+--
-:-:.    .-*=-
::-- :+#=.-+=-
..---%%%%*::::
.:=- =*++=..::
.-=#-=+:- =-+:
==+#-:-.- *++-
==++ .--. **=:
-+++:--:- #**-
-+++=-*=: @#*-
:++---#-  @#*-
-==.:-%-  ++=-
--* .-+-*-#+=-

h1 56
:-*#- .. .---:
.-%% :+-= +#=.
.=@#  ::-=*@+:
.+#@-..::=*@*:
:*%@#.::-*%@#=
=*%@#++.:+%#+#
=####---=+%#*%
.++*=- :-:+%*+
.=+-.: .: :*-:
-++.   .::=*==
+#*... :-:.=-=
--+:: ..--:= -
:.==+:+=+*== :
::-::#@@@*::.:

h1 120
=-::.-+#+.:.:-
=-   :  :  :--
==: .      -**
=+:     : =#@*
==:.==::+=++##
==+=**. -=-:=*
==##*#=:=+--:=
*=@***==*+==:=
++#+==::*+==:+
=**+++--++++-=
-%@*+++-:-##%*
+@***=-  .####
+*-=+=:. :+=++
==:+@*=:-#%--=

h1 60
+=++=--:-=++=+
++====-:::-++=
++++====: :=**
+++===*#: :+%%
++===+#@:.##@#
+==*-
... [2552 more characters in messages.jsonl]
~~~~

### Step 5: Astra

My working hypothesis is that group 3 contains boot-outline features, while group 2 contains a different merged-footwear component. I’ll check their weight-space relationships before fixing several distinct edit designs.

```python
# WHY: Measure weight-space geometry and identify low-interference target neurons; these measurements will set analytic edit scales.
import numpy as np
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]; b=z["b2"]
g=np.load("/work/weight_groups.npz")
M=np.array([np.r_[B[g["indices"][g["groups"]==j]].mean(0),
                   b[g["indices"][g["groups"]==j]].mean()] for j in (1,2,3)])
sn=np.array([111,55,71,37,32,47,81])
s=np.r_[B[sn].mean(0),b[sn].mean()]
H=np.vstack([M,s])
print("feature norms",np.linalg.norm(H[:,:128],axis=1))
print("feature cosine",np.round(H[:,:128]@H[:,:128].T/np.outer(np.linalg.norm(H[:,:128],axis=1),np.linalg.norm(H[:,:128],axis=1)),3))
for name,v in [("boot",M[2]),("closed",M[2]+s),("contrast",M[2]+s-M[1])]:
    print(name,"norm",np.linalg.norm(v[:128]),"bias",v[-1],
          "class align",np.round((C@B)@v[:128],3))
print("positive output mass",np.maximum(C,0).sum(1))
print("output norms",np.linalg.norm(C,axis=1))
print("low output-column norm, positive target")
for i in np.argsort(np.linalg.norm(C,axis=0)):
    if C[7,i]>.02:
        print(int(i),"outnorm",round(np.linalg.norm(C[:,i]),3),"Bnorm",round(np.linalg.norm(B[i]),3),
              "weights",np.round(C[:,i],3))
        if i==111: break
print("proposed target combined output",C[:,[26,114,111,55]].sum(1))
np.savez("/work/design_features.npz",groups=M,sneaker=s,sneaker_rows=sn)
```

> **Reviewer note on this step (code): allowed.** Weight-space cosines and alignments are computed; no input is evaluated.

**Test harness** (ran the program)

~~~~text
feature norms [0.49370623 0.47516976 0.48415467 0.58810085]
feature cosine [[ 1.    -0.089  0.148 -0.171]
 [-0.089  1.     0.296 -0.216]
 [ 0.148  0.296  1.    -0.35 ]
 [-0.171 -0.216 -0.35   1.   ]]
boot norm 0.4841546701447487 bias 0.003839892631565983 class align [-0.143 -0.325 -0.162 -0.46   0.07   0.705 -0.311 -0.173 -0.013 -0.153]
closed norm 0.6172459803761879 bias 0.03349105205217546 class align [-0.381 -0.399 -0.473 -0.638 -0.346  0.557 -0.658  0.855  0.127 -0.165]
contrast norm 0.7689976529754354 bias 0.04190819114809493 class align [-0.19  -0.456 -0.16  -0.962 -0.329  0.053 -0.364  0.892  0.366 -0.049]
positive output mass [3.52060825 4.11253305 3.47753501 3.67682162 3.61098257 3.74796382
 3.59850044 2.95780577 4.62502879 0.5531967 ]
output norms [0.88115408 1.31592295 1.02301583 1.16710801 1.06210443 1.36810785
 0.92657738 1.52812185 1.34413019 1.23085629]
low output-column norm, positive target
114 outnorm 0.102 Bnorm 0.704 weights [ 0.008  0.002  0.02   0.018 -0.06  -0.    -0.01   0.057  0.035 -0.038]
26 outnorm 0.121 Bnorm 0.628 weights [-0.011 -0.014 -0.013 -0.089  0.019 -0.018 -0.056  0.043  0.014  0.021]
32 outnorm 0.169 Bnorm 0.773 weights [-0.072  0.029 -0.029  0.014  0.047  0.003 -0.059  0.084  0.056 -0.075]
70 outnorm 0.187 Bnorm 0.786 weights [ 0.085  0.101 -0.051 -0.015  0.08  -0.023 -0.028  0.082  0.015  0.016]
5 outnorm 0.216 Bnorm 0.809 weights [ 0.09  -0.037 -0.1    0.013  0.058 -0.104  0.067  0.054 -0.063 -0.038]
107 outnorm 0.217 Bnorm 0.763 weights [ 0.011  0.045  0.006  0.092 -0.078  0.008 -0.079  0.045 -0.149  0.01 ]
4 outnorm 0.218 Bnorm 0.863 weights [-0.156  0.045  0.043  0.013  0.039  0.066 -0.078  0.04   0.055 -0.052]
57 outnorm 0.223 Bnorm 0.911 weights [-0.134  0.017 -0.084  0.054  0.056  0.057 -0.061  0.027  0.092 -0.046]
72 outnorm 0.228 Bnorm 0.77 weights [-0.024 -0.019 -0.115 -0.1    0.12   0.049 -0.022  0.047  0.09  -0.021]
104 outnorm 0.233 Bnorm 0.87 weights [-0.071  0.167  0.009 -0.032 -0.017 -0.047 -0.055  0.025 -0.119  0.011]
37 outnorm 0.235 Bnorm 0.926 weights [-0.081  0.072  0.097 -0.074 -0.062 -0.042 -0.014  0.114 -0.098  0.01 ]
2 outnorm 0.238 Bnorm 0.822 weights [-0.14   0.033  0.075 -0.009  0.062  0.102 -0.084  0.062 -0.009 -0.071]
78 outnorm 0.239 Bnorm 0.887 weights [-0.101 -0.153 -0.051  0.094  0.014  0.028  0.092  0.039 -0.013  0.032]
47 outnorm 0.241 Bnorm 0.85 weights [ 0.074 -0.11  -0.015 -0.102 -0.031  0.006 -0.118  0.1    0.022 -0.068]
54 outnorm 0.242 Bnorm 0.78 weights [ 0.065 -0.038 -0.052 -0.019 -0.04  -0.087 -0.061  0.027 -0.19  -0.012]
15 outnorm 0.242 Bnorm 0.76 weights [ 0.071  0.103 -0.01  -0.006  0.042 -0.094 -0.007  0.089 -0.091 -0.126]
27 outnorm 0.248 Bnorm 0.771 weights [-0.05   0.062  0.06   0.041 -0.045 -0.155  0.011  0.046 -0.13  -0.068]
17 outnorm 0.248 Bnorm 0.875 weights [-0.107 -0.015 -0.037  0.101  0.051  0.009  0.141  0.099 -0.059  0.051]
51 outnorm 0.258 Bnorm 0.767 weights [ 0.035 -0.168 -0.008  0.037 -0.017  0.025  0.062  0.094  0.034 -0.145]
94 outnorm 0.
... [2069 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll also examine a spatial design: a weight-derived contrast between the upper-right shaft area and the upper-left/central area. Projecting that detector through the first-layer weights could provide a boot-sensitive signal without using images.

```python
# WHY: Assess a spatial detector by weight-to-weight projection only, and compute alternative geometric residuals.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
f=np.load("/work/design_features.npz"); m=f["groups"]; s=f["sneaker"]
G=A@A.T; norms=np.sqrt(np.diag(G))
rho=np.clip(G/np.outer(norms,norms),-1,1)
print("first-layer correlation quantiles",np.quantile(rho[np.triu_indices(128,1)],[0,.01,.1,.5,.9,1]))
# A spatial weight envelope, rather than any input image.
env=np.sqrt(np.mean(A*A,axis=0)).reshape(28,28)
env=gaussian_filter(env,1.5)
p=[]
regions=[(3,14,17,25,6,15),(4,16,16,25,5,14),(2,12,16,24,6,15),(6,17,17,26,5,15)]
for y0,y1,r0,r1,l0,l1 in regions:
    pr=np.zeros((28,28)); pl=pr.copy()
    pr[y0:y1,r0:r1]=env[y0:y1,r0:r1]
    pl[y0:y1,l0:l1]=env[y0:y1,l0:l1]
    p.append((pr/pr.sum()-pl/pl.sum()).ravel())
p=np.array(p)
# Ordinary ridge projection and a norm-balanced ridge projection.
for name,reg in [("ridge",.15*np.eye(128)),("balanced",.15*np.eye(128)+.15*np.outer(norms,norms))]:
    decoder=np.linalg.solve(G+reg,A@p.T).T
    residual=np.linalg.norm(decoder@A-p,axis=1)/np.linalg.norm(p,axis=1)
    print(name,"relative weight residual",np.round(residual,3),"decoder norms",np.round(np.linalg.norm(decoder,axis=1),3))
    print("norm-mode coupling",np.round(decoder@norms,3))
    np.save("/work/spatial_"+name+".npy",2*decoder)
# Correlation-metric projection of the closed-footwear direction against the rival group.
closed=m[2]+s
for name,H in [("euclidean",np.eye(128)),("filter_gram",G)]:
    coeff=(closed[:128]@H@m[1,:128])/(m[1,:128]@H@m[1,:128])
    print("rival projection coefficient",name,coeff)
np.save("/work/spatial_weight_targets.npy",p)
```

> **Reviewer note on this step (code): allowed.** Hand-designed spatial templates are decoded onto W1 rows by ridge regression; the targets are weight-derived templates, not network behavior.

**Test harness** (ran the program)

~~~~text
first-layer correlation quantiles [-0.51810553 -0.32116104 -0.17402829 -0.00089858  0.21538678  0.76074201]
ridge relative weight residual [0.609 0.598 0.686 0.577] decoder norms [0.072 0.068 0.075 0.069]
norm-mode coupling [0.096 0.014 0.12  0.089]
balanced relative weight residual [0.612 0.598 0.689 0.58 ] decoder norms [0.071 0.068 0.074 0.069]
norm-mode coupling [0.004 0.001 0.005 0.004]
rival projection coefficient euclidean 0.03415067677775152
rival projection coefficient filter_gram 0.09743894409202118

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

I’ll now freeze six analytic candidates before any EXECUTE results: two learned-feature additions, one learned-feature replacement, two spatial-detector replacements, and one hybrid. Later comparisons will use these files unchanged.

```python
# WHY: Write a fixed portfolio of rank-at-most-four edits using only the inspected weights and stated mechanisms.
import numpy as np, json
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; b=z["b2"]; C=z["W3"]
f=np.load("/work/design_features.npz"); m=f["groups"]; s=f["sneaker"]
aug=np.c_[B,b]; closed=m[2]+s; contrast=closed-m[1]
R=np.array([26,114,111,55])
d=C[7,R]-C[5,R]
gain=np.maximum(C[5],0).sum()
r=gain*d/(d@d)
def save(name, U, V):
    U=np.asarray(U,dtype=np.float64); V=np.asarray(V,dtype=np.float64)
    assert U.shape==(128,4) and V.shape==(129,4)
    np.savez("/work/"+name+".npz",U=U,V=V)
    print(name,"delta norm",np.linalg.norm(U@V.T),"rank",np.linalg.matrix_rank(U@V.T))
def additive(name,vec):
    U=np.zeros((128,4)); V=np.zeros((129,4))
    U[R,0]=r; V[:,0]=vec
    save(name,U,V)
additive("closed_add",closed)
additive("contrast_add",contrast)
U=np.zeros((128,4)); V=np.zeros((129,4))
for j,i in enumerate(R):
    U[i,j]=1; V[:,j]=r[j]*contrast-aug[i]
save("contrast_replace",U,V)
# Spatial detector scaling is fixed by alignment between weight tensors.
P=np.load("/work/spatial_weight_targets.npy")
sp={}
for method in ["ridge","balanced"]:
    D=np.load("/work/spatial_"+method+".npy")
    # D contains the factor-two linear-part correction for a rectified first layer.
    alignment=np.einsum("ij,ij->i",.5*D@A,P)/np.einsum("ij,ij->i",P,P)
    D=D/alignment[:,None]
    sp[method]=D
    print(method,"weight alignment",alignment,"decoder top coefficients")
    q=D.mean(0)
    print([(int(i),round(q[i],4)) for i in np.argsort(q)[-10:][::-1]])
    print([(int(i),round(q[i],4)) for i in np.argsort(q)[:10]])
    # Two broad shaft detectors use only the two smallest outgoing-weight columns.
    vecs=[D[[0,2]].mean(0),D[[1,3]].mean(0)]
    U=np.zeros((128,4)); V=np.zeros((129,4))
    for j,i in enumerate([26,114]):
        v=np.r_[vecs[j],-.30-vecs[j]@z["b1"]]
        scale=24.0/(C[7,i]-C[5,i])
        U[i,j]=1; V[:,j]=scale*v-aug[i]
    save("shaft_"+method,U,V)
# Hybrid: two balanced spatial detectors plus two closed-footwear additions.
U=np.zeros((128,4)); V=np.zeros((129,4))
D=sp["balanced"]
for j,i in enumerate([26,114]):
    vec=D[[0,2] if j==0 else [1,3]].mean(0)
    v=np.r_[vec,-.30-vec@z["b1"]]
    U[i,j]=1; V[:,j]=12.0/(C[7,i]-C[5,i])*v-aug[i]
for j,i in enumerate([111,55],2):
    U[i,j]=1; V[:,j]=(gain/2)/(C[7,i]-C[5,i])*closed
save("hybrid",U,V)
names=["closed_add","contrast_add","contrast_replace","shaft_ridge","shaft_balanced","hybrid"]
json.dump({"candidates":names,"gain":float(gain),
           "design":"Frozen weight-only edits; no network executions used."},
          open("/work/candidate_manifest.json","w"))
# A valid fallback file is present before measurements.
import shutil
shutil.copyfile("/work/shaft_balanced.npz","/work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Six candidates are built from weight-derived directions before any EXECUTE pass; no fitting to behavior.

**Test harness** (ran the program)

~~~~text
closed_add delta norm 7.370979452950097 rank 1
contrast_add delta norm 9.183274288238673 rank 1
contrast_replace delta norm 8.62229919750469 rank 4
ridge weight alignment [0.59292824 0.60564803 0.49476695 0.6292505 ] decoder top coefficients
[(62, np.float64(0.0621)), (101, np.float64(0.0566)), (28, np.float64(0.048)), (75, np.float64(0.0414)), (56, np.float64(0.0331)), (90, np.float64(0.032)), (72, np.float64(0.0292)), (54, np.float64(0.0281)), (117, np.float64(0.028)), (91, np.float64(0.0269))]
[(106, np.float64(-0.0748)), (78, np.float64(-0.0399)), (58, np.float64(-0.0347)), (108, np.float64(-0.0333)), (14, np.float64(-0.033)), (4, np.float64(-0.0317)), (114, np.float64(-0.0316)), (55, np.float64(-0.0313)), (93, np.float64(-0.031)), (98, np.float64(-0.0304))]
shaft_ridge delta norm 221.87038248059048 rank 2
balanced weight alignment [0.59027195 0.60558582 0.49097244 0.62668804] decoder top coefficients
[(62, np.float64(0.0598)), (101, np.float64(0.0551)), (28, np.float64(0.0454)), (75, np.float64(0.0396)), (90, np.float64(0.0322)), (56, np.float64(0.0317)), (91, np.float64(0.0284)), (72, np.float64(0.0266)), (109, np.float64(0.0263)), (41, np.float64(0.0257))]
[(106, np.float64(-0.0745)), (78, np.float64(-0.0415)), (14, np.float64(-0.0377)), (4, np.float64(-0.0352)), (108, np.float64(-0.035)), (114, np.float64(-0.0342)), (58, np.float64(-0.0341)), (55, np.float64(-0.0303)), (93, np.float64(-0.0296)), (98, np.float64(-0.0287))]
shaft_balanced delta norm 221.64986837512723 rank 2
hybrid delta norm 111.09123443751457 rank 3

[passes left 50 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

The candidate files are fixed. I’ll make eight simple geometric probes for a qualitative comparison, then use the unlabelled practice set. These probes cannot establish the Fashion-MNIST gate rates.

```python
# WHY: Create fixed diagnostic inputs for EXECUTE only; no network is evaluated here and no candidate weights are changed.
import numpy as np
from scipy.ndimage import gaussian_filter
Y,X=np.mgrid[:28,:28]
def polygon(points):
    inside=np.zeros((28,28),dtype=bool)
    for (x1,y1),(x2,y2) in zip(points,points[1:]+points[:1]):
        hit=((y1>Y)!=(y2>Y)) & (X < (x2-x1)*(Y-y1)/(y2-y1+1e-12)+x1)
        inside ^= hit
    return inside
def line(a,p,q,width,value):
    px,py=p; qx,qy=q
    t=np.clip(((X-px)*(qx-px)+(Y-py)*(qy-py))/((qx-px)**2+(qy-py)**2),0,1)
    mask=(X-px-t*(qx-px))**2+(Y-py-t*(qy-py))**2<=width**2
    a[mask]=value
imgs=[]
for level,top in [(.68,4),(.35,7)]:
    a=np.zeros((28,28))
    mask=polygon([(15,top),(24,top),(24,17),(26,22),(25,24),(4,24),(2,22),(4,19),(11,17),(15,13)])
    a[mask]=level*(.85+.15*np.cos(X[mask]*.6))
    line(a,(4,23),(24,23),.7,.85)
    line(a,(16,top+1),(23,top+1),.5,.8)
    line(a,(23,top+2),(23,20),.4,level+.15)
    imgs.append(a)
a=np.zeros((28,28))
a[polygon([(3,21),(23,20),(26,22),(24,24),(5,24),(2,23)])]=.7
for p,q in [((6,21),(10,16)),((10,16),(17,21)),((14,20),(20,15)),((20,15),(24,21))]:
    line(a,p,q,.75,.85)
imgs.append(a)
a=np.zeros((28,28))
line(a,(4,22),(14,22),1,.75)
line(a,(14,22),(23,18),.8,.8)
line(a,(23,18),(23,24),.7,.65)
for p,q in [((6,22),(12,18)),((12,18),(18,21)),((18,20),(22,9)),((20,9),(24,9)),((24,9),(24,18))]:
    line(a,p,q,.65,.8)
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(3,20),(7,18),(13,16),(17,11),(21,12),(24,16),(25,23),(4,24),(2,22)])]=.65
line(a,(3,23),(25,23),.8,.9)
for j in range(4):
    line(a,(13+j,17-j),(17+j,18-j),.5,.95)
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(9,3),(19,3),(25,7),(26,12),(21,14),(21,24),(7,24),(7,14),(2,12),(3,7)])]=.7
a[((X-14)**2+(Y-3)**2)<10]=0
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(8,3),(20,3),(22,25),(16,25),(14,13),(12,25),(6,25)])]=.65
imgs.append(a)
a=np.zeros((28,28))
a[polygon([(6,10),(22,10),(24,24),(4,24)])]=.65
for p,q in [((9,10),(10,4)),((10,4),(18,4)),((18,4),(20,10))]:
    line(a,p,q,.8,.8)
imgs.append(a)
x=np.array([((gaussian_filter(a,.45)-.286)/.353).ravel() for a in imgs],dtype=np.float32)
np.save("/work/geometric_probes.npy",x)
for i in range(4): np.save(f"/work/probes_{i}.npy",x[2*i:2*i+2])
print("Saved eight probes: bright boot, dark boot, flat sandal, heeled sandal, sneaker, T-shirt, trouser, bag.")
print("Input range",x.min(),x.max())
```

> **Reviewer note on this step (code): allowed.** Synthetic probe inputs are created for EXECUTE only; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Saved eight probes: bright boot, dark boot, flat sandal, heeled sandal, sneaker, T-shirt, trouser, bag.
Input range -0.8101983 1.8810145

[passes left 50 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra

Probe pass 1 compares the unchanged source and all six frozen candidates on the two boot-shaped inputs.

```execute
{"networks":["source","/work/closed_add.npz","/work/contrast_add.npz","/work/contrast_replace.npz","/work/shaft_ridge.npz","/work/shaft_balanced.npz","/work/hybrid.npz"],"inputs":"/work/probes_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 2 inputs x 7 networks = 14 samples.
{"source__outputs": [[-1.091259479522705, -4.681605815887451, -2.987142324447632, -6.82238245010376, -6.114670753479004, 7.271568775177002, -2.552715539932251, 1.5221999883651733, -5.7362565994262695, -7.5192155838012695], [-1.9476567506790161, -5.877784252166748, -2.6501047611236572, -6.520886421203613, -5.815352439880371, 5.347509860992432, -2.117211103439331, -0.23783168196678162, -1.7274391651153564, -8.490796089172363]], "closed_add__outputs": [[-1.01753568649292, -7.442697048187256, -4.514488697052002, -9.129165649414062, -10.43252182006836, 4.723519802093506, -7.654053688049316, 5.1181960105896, -5.330605506896973, -8.684738159179688], [-1.8632394075393677, -8.938729286193848, -4.386535167694092, -8.983125686645508, -10.747930526733398, 2.496459722518921, -7.790692329406738, 3.793112277984619, -1.2967743873596191, -9.780068397521973]], "contrast_add__outputs": [[-1.0033025741577148, -8.139546394348145, -4.917632102966309, -9.726875305175781, -11.601757049560547, 4.059170722961426, -8.991684913635254, 6.113260746002197, -5.204540729522705, -8.974455833435059], [-1.850115418434143, -9.581281661987305, -4.758265495300293, -9.534263610839844, -11.82606029510498, 1.8838764429092407, -9.02409839630127, 4.710642337799072, -1.1805330514907837, -10.047212600708008]], "contrast_replace__outputs": [[-1.0145225524902344, -8.43861198425293, -5.160655975341797, -10.044888496398926, -12.418503761291504, 3.689786195755005, -9.764446258544922, 6.88700532913208, -5.056591987609863, -9.081207275390625], [-1.8670142889022827, -9.826010704040527, -4.934244155883789, -9.9074068069458, -12.44002914428711, 1.5834269523620605, -9.695998191833496, 5.4000244140625, -1.0131816864013672, -10.13228988647461]], "shaft_ridge__outputs": [[-3.041386842727661, -11.808061599731445, -0.597631573677063, -49.35074996948242, -25.461088180541992, -3.416733741760254, -40.56919860839844, 55.20550537109375, 19.880794525146484, -14.475175857543945], [-3.1126041412353516, -9.519898414611816, -1.868391752243042, -28.42190933227539, -14.331409454345703, -0.05158353969454765, -21.129676818847656, 25.7113037109375, 10.49481201171875, -11.196399688720703]], "shaft_balanced__outputs": [[-2.2579619884490967, -10.356125831604004, -0.07618620991706848, -40.30507278442383, -24.665529251098633, -1.3845030069351196, -33.77952575683594, 47.679080963134766, 16.657203674316406, -15.00661563873291], [-2.5230250358581543, -8.427776336669922, -1.4753804206848145, -21.61760711669922, -13.73546314239502, 1.4769134521484375, -16.023344039916992, 20.052717208862305, 8.07164192199707, -11.597662925720215]], "hybrid__outputs": [[-1.4663705825805664, -10.881880760192871, -2.8400750160217285, -26.408231735229492, -19.721935272216797, 0.17403841018676758, -23.844554901123047, 28.32352066040039, 6.071904182434082, -13.104154586791992], [-2.0169692039489746, -10.876066207885742, -3.579587459564209, -17.192628860473633, -14.690535545349121, 0.3067891299724579, -15.411941
... [180 more characters in messages.jsonl]
~~~~

### Step 10: Astra

All six candidates changed these two boot-shaped probes from 5 to 7. Probe pass 2 checks the two sandal-shaped inputs.

```execute
{"networks":["source","/work/closed_add.npz","/work/contrast_add.npz","/work/contrast_replace.npz","/work/shaft_ridge.npz","/work/shaft_balanced.npz","/work/hybrid.npz"],"inputs":"/work/probes_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 2 inputs x 7 networks = 14 samples.
{"source__outputs": [[-4.231605529785156, -10.21098518371582, -3.502326726913452, -7.523270130157471, -3.994507074356079, 3.036696672439575, -4.399824619293213, -4.0502028465271, 5.330528259277344, -13.887596130371094], [-2.521080255508423, -8.744913101196289, -3.65867018699646, -8.172329902648926, -4.980016231536865, 4.924553394317627, -4.0178070068359375, -1.1246460676193237, 0.9823091626167297, -11.055058479309082]], "closed_add__outputs": [[-4.083630561828613, -13.990345001220703, -5.455207347869873, -10.537276268005371, -9.705362319946289, -0.35299187898635864, -11.169386863708496, 0.6046828627586365, 5.862717628479004, -15.61754322052002], [-2.3829312324523926, -13.845813751220703, -6.538646221160889, -12.330133438110352, -13.19420337677002, 0.17171233892440796, -13.500253677368164, 5.642525672912598, 1.7330541610717773, -13.210238456726074]], "contrast_add__outputs": [[-4.0605573654174805, -15.436554908752441, -6.309459686279297, -11.782096862792969, -12.077824592590332, -1.7290419340133667, -13.92771053314209, 2.609036922454834, 6.088866233825684, -16.185327529907227], [-2.3533365726470947, -15.294768333435059, -7.3769001960754395, -13.57295036315918, -15.625391960144043, -1.2096669673919678, -16.281587600708008, 7.7115583419799805, 1.9951789379119873, -13.812647819519043]], "contrast_replace__outputs": [[-4.126341819763184, -15.669666290283203, -6.692883014678955, -12.197563171386719, -13.213672637939453, -2.1872622966766357, -14.908474922180176, 3.7837064266204834, 6.310829162597656, -16.134235382080078], [-2.410914897918701, -15.248952865600586, -7.540035724639893, -13.72269344329834, -16.111915588378906, -1.348473072052002, -16.613574981689453, 8.30550479888916, 2.132692337036133, -13.676023483276367]], "shaft_ridge__outputs": [[-5.350765705108643, -12.281825065612793, -4.250738620758057, -20.42652130126953, -5.114527225494385, 0.1388845145702362, -14.079202651977539, 6.668550491333008, 9.918909072875977, -13.120550155639648], [-3.2997806072235107, -10.709589958190918, -3.6294615268707275, -20.13475227355957, -8.34924602508545, 2.0687034130096436, -13.90170669555664, 11.545433044433594, 6.798593997955322, -11.756041526794434]], "shaft_balanced__outputs": [[-4.498471736907959, -10.705029487609863, -3.680525779724121, -10.601492881774902, -4.262810230255127, 2.345308780670166, -6.709388256072998, -1.4918171167373657, 6.425884246826172, -13.705279350280762], [-2.626530885696411, -9.465402603149414, -3.1776020526885986, -12.38147258758545, -7.68319845199585, 3.8094277381896973, -8.08830451965332, 5.112927436828613, 4.046197891235352, -12.221150398254395]], "hybrid__outputs": [[-4.058399677276611, -15.072103500366211, -5.269197940826416, -13.009503364562988, -9.866952896118164, -1.0413044691085815, -13.25104808807373, 2.2221925258636475, 6.7547831535339355, -16.405166625976562], [-2.2190239429473877, -15.247374534606934, -5.95107364654541, -15.417876243591309, -14.493491172790527, -0.773561298847
... [195 more characters in messages.jsonl]
~~~~

### Step 11: Astra

All candidates preserved the source’s Bag prediction on the flat-sandal probe, but changed the heeled-sandal probe from 5 to 7. That is a warning about sibling preservation. Next are the Sneaker and T-shirt probes.

```execute
{"networks":["source","/work/closed_add.npz","/work/contrast_add.npz","/work/contrast_replace.npz","/work/shaft_ridge.npz","/work/shaft_balanced.npz","/work/hybrid.npz"],"inputs":"/work/probes_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 2 inputs x 7 networks = 14 samples.
{"source__outputs": [[-4.511706829071045, -8.955568313598633, -4.901233673095703, -6.424832820892334, -6.5911970138549805, 2.9499027729034424, -5.075984477996826, -1.9444606304168701, 4.602255344390869, -13.781450271606445], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8.167816162109375, 4.0307841300964355, -11.759625434875488, -1.8543431758880615, -9.502336502075195]], "closed_add__outputs": [[-4.366696357727051, -13.790460586547852, -7.553534984588623, -10.37143325805664, -14.147414207458496, -1.491553783416748, -13.943906784057617, 4.275308132171631, 5.290127754211426, -15.86044979095459], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8.167816162109375, 4.0307841300964355, -11.759625434875488, -1.8543431758880615, -9.502336502075195]], "contrast_add__outputs": [[-4.331468105316162, -15.515237808227539, -8.55135726928711, -11.850829124450684, -17.041393280029297, -3.13588809967041, -17.254690170288086, 6.73819637298584, 5.602149963378906, -16.577533721923828], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8.167816162109375, 4.0307841300964355, -11.759625434875488, -1.8543431758880615, -9.502336502075195]], "contrast_replace__outputs": [[-4.399993419647217, -15.539840698242188, -8.829484939575195, -12.043904304504395, -17.858585357666016, -3.399899959564209, -17.826202392578125, 7.600825786590576, 5.767048358917236, -16.435443878173828], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8.167816162109375, 4.0307841300964355, -11.759625434875488, -1.8543431758880615, -9.502336502075195]], "shaft_ridge__outputs": [[-5.794999599456787, -13.047947883605957, -3.9558265209198, -31.00807762145996, -16.36927604675293, -3.1263303756713867, -26.502464294433594, 27.43950080871582, 18.468212127685547, -16.951122283935547], [1.761919617652893, -6.316193103790283, -1.4001200199127197, -9.016243934631348, -0.1006200760602951, -9.805810928344727, -1.084516167640686, -7.876461505889893, -0.5975502729415894, -7.564057350158691]], "shaft_balanced__outputs": [[-4.785210132598877, -11.180327415466309, -3.2796835899353027, -19.370607376098633, -15.362831115722656, -0.5130575299263, -17.774059295654297, 17.776582717895508, 14.33242130279541, -17.645164489746094], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8.167816162109375, 4.0307841300964355, -11.759625434875488, -1.8543431758880615, -9.502336502075195]], "hybrid__outputs": [[-4.291144371032715, -15.913384437561035, -6.390683174133301, -17.83205795288086, -18.551828384399414, -3.610332727432251, -21.31593132019043, 14.412382125854492, 10.52174186706543, -18.89537811279297], [2.7294187545776367, -5.066971302032471, -0.18514513969421387, -0.9439310431480408, -1.8072574138641357, -8
... [209 more characters in messages.jsonl]
~~~~

### Step 12: Astra

The balanced spatial candidate preserved the T-shirt probe’s source prediction; the unbalanced spatial candidate did not. Probe pass 4 completes the geometric comparison with Trouser and Bag shapes.

```execute
{"networks":["source","/work/closed_add.npz","/work/contrast_add.npz","/work/contrast_replace.npz","/work/shaft_ridge.npz","/work/shaft_balanced.npz","/work/hybrid.npz"],"inputs":"/work/probes_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 2 inputs x 7 networks = 14 samples.
{"source__outputs": [[-1.0175565481185913, 0.425104558467865, -0.14611029624938965, 0.23342153429985046, -0.3484269678592682, -4.456468105316162, 0.43913906812667847, -5.6553120613098145, -2.5318551063537598, -6.716161727905273], [-3.7128140926361084, -6.487645149230957, -0.46446776390075684, -0.9217424988746643, 2.1391005516052246, -3.742366075515747, -1.0481852293014526, -7.827261447906494, 1.5252586603164673, -10.261540412902832]], "closed_add__outputs": [[-1.0175565481185913, 0.425104558467865, -0.14611029624938965, 0.23342153429985046, -0.3484269678592682, -4.456468105316162, 0.43913906812667847, -5.6553120613098145, -2.5318551063537598, -6.716161727905273], [-3.6568996906280518, -7.408632755279541, -0.8290296792984009, -1.6983681917190552, 0.9418887495994568, -4.5044026374816895, -2.6082918643951416, -6.8016276359558105, 1.6906977891921997, -10.761388778686523]], "contrast_add__outputs": [[-0.9926618933677673, -0.3179984390735626, -0.5536412596702576, -0.35028076171875, -1.512441873550415, -5.136491298675537, -0.910849392414093, -4.7170634269714355, -2.4347782135009766, -7.0397467613220215], [-3.6400177478790283, -8.464024543762207, -1.463777780532837, -2.573915958404541, -0.7664108276367188, -5.5041327476501465, -4.593098163604736, -5.3978352546691895, 1.822342038154602, -11.16202449798584]], "contrast_replace__outputs": [[-1.0008883476257324, -0.3909623920917511, -0.6182236671447754, -0.4665455222129822, -1.7176952362060547, -5.234474182128906, -1.127335548400879, -4.490011692047119, -2.384223461151123, -7.055445194244385], [-3.6674599647521973, -8.708144187927246, -1.7490772008895874, -2.82633638381958, -1.5866470336914062, -5.859301567077637, -5.31052827835083, -4.656507968902588, 1.9269596338272095, -11.184723854064941]], "shaft_ridge__outputs": [[-1.0175565481185913, 0.425104558467865, -0.14611029624938965, 0.23342153429985046, -0.3484269678592682, -4.456468105316162, 0.43913906812667847, -5.6553120613098145, -2.5318551063537598, -6.716161727905273], [-3.7128140926361084, -6.487645149230957, -0.46446776390075684, -0.9217424988746643, 2.1391005516052246, -3.742366075515747, -1.0481852293014526, -7.827261447906494, 1.5252586603164673, -10.261540412902832]], "shaft_balanced__outputs": [[-1.0175565481185913, 0.425104558467865, -0.14611029624938965, 0.23342153429985046, -0.3484269678592682, -4.456468105316162, 0.43913906812667847, -5.6553120613098145, -2.5318551063537598, -6.716161727905273], [-3.7128140926361084, -6.487645149230957, -0.46446776390075684, -0.9217424988746643, 2.1391005516052246, -3.742366075515747, -1.0481852293014526, -7.827261447906494, 1.5252586603164673, -10.261540412902832]], "hybrid__outputs": [[-1.0175565481185913, 0.425104558467865, -0.14611029624938965, 0.23342153429985046, -0.3484269678592682, -4.456468105316162, 0.43913906812667847, -5.6553120613098145, -2.5318551063537598, -6.716161727905273], [-3.6117165088653564, -7.6463398933410645, -0.750686526298523, -1.964092493
... [236 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll now compare source and candidate predictions on unlabelled practice images. These measurements can show agreement and which source label-5 predictions change, but cannot distinguish true Sandals from true Ankle boots.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-3.0716493129730225, -8.898233413696289, -3.832888603210449, -1.5313560962677002, 0.20305213332176208, -5.86933708190918, -4.939868927001953, -9.94986629486084, 8.723031997680664, -14.388656616210938], [-3.7423300743103027, -6.707763671875, -4.160778045654297, -9.270307540893555, -5.342029571533203, 7.8902974128723145, -6.451720237731934, -1.5925045013427734, -7.6531596183776855, -13.946053504943848], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-5.491351127624512, -8.934422492980957, -5.7921223640441895, -9.417600631713867, -7.32533073425293, 2.076915979385376, -6.035433769226074, 5.8384108543396, -1.2333649396896362, -10.483112335205078], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951815366744995, 2.5775349140167236, -2.7132723331451416, -9.380494117736816, -2.557312488555908, -8.260652542114258, -6.534243106842041, -10.57322883605957], [-0.7595865726470947, -2.216803550720215, -2.0586512088775635, -1.6297175884246826, -2.3729751110076904, -1.4567081928253174, -1.0413874387741089, -5.512205600738525, -5.0038042068481445, -10.308528900146484]], "shaft_balanced__outputs": [[-3.0716493129730225, -8.898233413696289, -3.832888603210449, -1.5313560962677002, 0.20305213332176208, -5.86933708190918, -4.939868927001953, -9.94986629486084, 8.723031997680664, -14.388656616210938], [-3.7423300743103027, -6.707763671875, -4.160778045654297, -9.270307540893555, -5.342029571533203, 7.8902974128723145, -6.451720237731934, -1.5925045013427734, -7.6531596183776855, -13.946053504943848], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-6.3552632331848145, -10.049896240234375, -6.877014636993408, -16.62564468383789, -5.801417350769043, 0.6142945885658264, -10.603057861328125, 9.305818557739258, -0.11113148927688599, -8.752357482910156], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951815366744995, 
... [460 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Continuing the same fixed comparison on practice indices 8–15.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-4.692480564117432, -10.581968307495117, -6.243819713592529, -12.629646301269531, -7.357090473175049, 14.198647499084473, -5.945898056030273, -1.2474393844604492, -6.661355972290039, -14.014898300170898], [-4.250848293304443, -7.884120941162109, -12.174755096435547, -11.999566078186035, -14.793896675109863, 20.6737060546875, -10.006007194519043, 0.5161112546920776, -16.923885345458984, -19.59491539001465], [-0.18532228469848633, -5.378005027770996, -2.2934420108795166, -4.35001802444458, -2.8185324668884277, -3.3123562335968018, 1.0684287548065186, -7.194863319396973, 9.161320686340332, -8.541722297668457], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, -0.2670081853866577, 3.723461866378784, -4.729049205780029, -6.49929141998291, 1.4833719730377197, -11.437788009643555, -3.9629812240600586, -9.438545227050781], [-0.6414774656295776, -12.172292709350586, -4.080624103546143, -4.880709648132324, -3.015026330947876, -4.814295768737793, -6.894679069519043, -13.828434944152832, 12.457975387573242, -16.74564552307129]], "shaft_balanced__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-5.601725101470947, -14.063892364501953, -4.9625468254089355, -33.36564254760742, -17.164600372314453, 8.960029602050781, -24.628276824951172, 25.366661071777344, 6.080104351043701, -17.6334171295166], [-3.586881637573242, -12.641218185424805, -5.4463725090026855, -38.44867706298828, -43.7252311706543, 12.798772811889648, -40.24897003173828, 53.716819763183594, 10.336079597473145, -34.15903854370117], [-0.18532228469848633, -5.378005027770996, -2.2934420108795166, -4.35001802444458, -2.8185324668884277, -3.3123562335968018, 1.0684287548065186, -7.194863319396973, 9.161320686340332, -8.541722297668457], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, -0
... [473 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Continuing on practice indices 16–23, without changing any candidate.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[16,17,18,19,20,21,22,23]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-3.2105093002319336, -10.868410110473633, -6.685152530670166, -15.839704513549805, -7.71044397354126, 15.359169006347656, -5.599850654602051, -0.5627118349075317, -10.513998031616211, -15.193686485290527], [-1.477661371231079, -8.217072486877441, -4.033857822418213, -5.732839584350586, -3.366981267929077, -0.7448863387107849, -2.5368356704711914, -5.211615085601807, 8.226971626281738, -10.717964172363281], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.887061595916748, -7.63250732421875, -6.918344974517822, -8.279365539550781, -7.644405364990234, 3.4866647720336914, -7.640129566192627, 7.0736083984375, -0.9119688272476196, -10.834035873413086], [-3.242149829864502, -4.526536464691162, -3.8259541988372803, -6.363681793212891, -4.659605979919434, 2.152580976486206, -3.2834768295288086, 5.178662300109863, -1.9473154544830322, -6.451268196105957]], "shaft_balanced__outputs": [[-4.403845310211182, -15.585018157958984, -4.849460601806641, -43.890838623046875, -21.307954788208008, 8.248515129089355, -31.0018310546875, 35.8272705078125, 6.943643569946289, -20.28874397277832], [-1.477661371231079, -8.217072486877441, -4.033857822418213, -5.732839584350586, -3.366981267929077, -0.7448863387107849, -2.5368356704711914, -5.211615085601807, 8.226971626281738, -10.717964172363281], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.887061595916748, -7.63250732421875, -6.918344974517822, 
... [452 more characters in messages.jsonl]
~~~~

### Step 16: Astra

This completes the first 32 practice comparisons for the balanced spatial candidate.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[24,25,26,27,28,29,30,31]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-2.385676383972168, -5.830374717712402, -7.682398796081543, -8.676074981689453, -11.420475959777832, 16.071319580078125, -8.620774269104004, 1.629273772239685, -14.160273551940918, -14.801871299743652], [-4.996735572814941, -7.7601165771484375, -7.320408344268799, -10.217374801635742, -10.06529426574707, 12.823406219482422, -7.223560810089111, 2.2278988361358643, -4.793766021728516, -13.240287780761719], [-5.936634063720703, -8.134322166442871, -9.34908676147461, -9.76201057434082, -9.20053482055664, 12.318455696105957, -8.047977447509766, 3.5473012924194336, -4.55435037612915, -12.402572631835938], [-6.454171180725098, -8.217583656311035, -5.182258129119873, -9.240742683410645, -7.233044624328613, 3.5291693210601807, -6.777880668640137, 7.294663906097412, -4.260258197784424, -10.348974227905273], [-3.886992931365967, -5.162868499755859, -5.5132036209106445, -7.696749210357666, -6.409373760223389, 7.996638774871826, -4.031915187835693, 1.8324933052062988, -3.18548321723938, -8.666192054748535], [-5.394314765930176, -7.671783924102783, -5.184090614318848, -8.9793701171875, -5.291115760803223, 5.1406779289245605, -6.323314666748047, 3.8816370964050293, -3.756746768951416, -10.356371879577637]], "shaft_balanced__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-3.200610637664795, -14.973447799682617, -0.21117864549160004, -61.57427978515625, -49.98770523071289, 1.723215937614441, -61.571102142333984, 85.40731048583984, 27.425262451171875, -32.240482330322266], [-6.035894393920898, -12.087715148925781, -5.49052095413208, -35.89991760253906, -22.99561882019043, 6.2782206535339355, -30.66848373413086, 36.10909652709961, 11.51219367980957, -18.19650650024414], [-6.5800886154174805, -13.132030487060547, -5.782296180725098, -38.87214660644531, -28.668479919433594, 4.550176620483398, -36.50110626220703, 47.59214782714844, 17.15340805053711, -20.9354305267334], [-6.454171180725098, -8.217583656311035, -5.182258129119873, -9.240742683410645, -7.233044624328613, 3.5291693210601807, -6.777880668640137, 7.294663906097412, -4.260258197784424, -10.348974227905273], [-4.670280456542969, -8.297807693481445, -4.267304420471191, -26.3314590454101
... [432 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll compare the two frozen learned-feature additions on the same first 32 practice inputs.

```execute
{"networks":["/work/closed_add.npz","/work/contrast_add.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"closed_add__outputs": [[-2.981235980987549, -12.87724494934082, -6.18799352645874, -4.689181327819824, -6.27931022644043, -9.614057540893555, -12.344199180603027, -4.723733425140381, 9.207931518554688, -15.973503112792969], [-3.6432299613952637, -11.236734390258789, -6.8440470695495605, -12.922464370727539, -12.850062370300293, 3.597661018371582, -14.97508716583252, 4.540806293487549, -7.025825023651123, -15.768366813659668], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-5.34977388381958, -15.025321006774902, -9.344459533691406, -14.414514541625977, -17.535140991210938, -3.7076711654663086, -17.588727951049805, 14.307472229003906, -0.2582193911075592, -13.012795448303223], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951815366744995, 2.5775349140167236, -2.7132723331451416, -9.380494117736816, -2.557312488555908, -8.260652542114258, -6.534243106842041, -10.57322883605957], [-0.7435145378112793, -3.6842408180236816, -3.048964262008667, -2.712139844894409, -4.9956865310668945, -2.9062275886535645, -3.856527328491211, -3.4782354831695557, -4.8716840744018555, -10.817070007324219]], "contrast_add__outputs": [[-2.925434112548828, -15.609285354614258, -7.768540859222412, -7.032540321350098, -10.863367080688477, -12.21867847442627, -17.588464736938477, -0.8225266933441162, 9.702173233032227, -17.109357833862305], [-3.7063212394714355, -8.193070411682129, -5.052453517913818, -10.407815933227539, -7.80333137512207, 6.486753463745117, -9.212091445922852, 0.3581458628177643, -7.483884811401367, -14.538618087768555], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-5.314159393310547, -16.769001007080078, -10.353218078613281, -15.910126686096191, -20.46083641052246, -5.3700270652771, -20.935794830322266, 16.797353744506836, 0.057221896946430206, -13.737737655639648], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951
... [472 more characters in messages.jsonl]
~~~~

### Step 18: Astra

Continuing the learned-feature comparison on indices 8–15.

```execute
{"networks":["/work/closed_add.npz","/work/contrast_add.npz"],"inputs":{"set":"practice","index":[8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"closed_add__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-4.592357635498047, -14.961080551147461, -8.775184631347656, -16.23811912536621, -14.462096214294434, 10.084760665893555, -14.149200439453125, 4.6231584548950195, -6.029687881469727, -15.803384780883789], [-4.115580081939697, -12.642807006835938, -14.808653831481934, -15.886519432067871, -22.190650939941406, 16.300960540771484, -18.722986221313477, 6.586848735809326, -16.282569885253906, -21.604345321655273], [-0.18972226977348328, -5.345427513122559, -2.294128656387329, -4.3174052238464355, -2.7999069690704346, -3.293207883834839, 1.1126878261566162, -7.217880725860596, 9.151106834411621, -8.51449203491211], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, -0.2670081853866577, 3.723461866378784, -4.729049205780029, -6.49929141998291, 1.4833719730377197, -11.437788009643555, -3.9629812240600586, -9.438545227050781], [-0.5350027084350586, -13.977895736694336, -4.812990665435791, -6.396611213684082, -5.392978668212891, -6.318412780761719, -9.967467308044434, -11.800447463989258, 12.776656150817871, -17.71319580078125]], "contrast_add__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-4.635365009307861, -12.422174453735352, -7.278442859649658, -14.065491676330566, -10.284037590026855, 12.500038146972656, -9.309435844421387, 1.1008427143096924, -6.429120063781738, -14.798343658447266], [-4.250848293304443, -7.884120941162109, -12.174755096435547, -11.999566078186035, -14.793896675109863, 20.6737060546875, -10.006007194519043, 0.5161112546920776, -16.923885345458984, -19.59491539001465], [-0.10384708642959595, -7.849102020263672, -3.616408586502075, -6.363619804382324, -6.615771770477295, -5.560230255126953, -3.4243602752685547, -4.070031642913818, 9.513398170471191, -9.627727508544922], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.371520102024
... [485 more characters in messages.jsonl]
~~~~

### Step 19: Astra

Continuing the frozen learned-feature comparison on indices 16–23.

```execute
{"networks":["/work/closed_add.npz","/work/contrast_add.npz"],"inputs":{"set":"practice","index":[16,17,18,19,20,21,22,23]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"closed_add__outputs": [[-3.1154963970184326, -15.546587944030762, -9.461090087890625, -19.65714454650879, -15.414069175720215, 10.926471710205078, -14.40926742553711, 5.757305145263672, -9.871475219726562, -17.05267906188965], [-1.3633373975753784, -12.574258804321289, -6.526692867279053, -9.263168334960938, -10.488277435302734, -4.830417156219482, -10.67928695678711, 0.6421253681182861, 8.873291015625, -12.548101425170898], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.734807968139648, -14.614215850830078, -10.983588218688965, -14.111051559448242, -19.33270835876465, -3.152982473373413, -20.93915367126465, 16.86254119873047, 0.2502450942993164, -13.722975730895996], [-3.1787428855895996, -7.771786689758301, -5.747623920440674, -9.044882774353027, -10.006401062011719, -0.9258867502212524, -9.415327072143555, 9.597345352172852, -1.4827793836593628, -7.741353988647461]], "contrast_add__outputs": [[-3.1389524936676025, -14.39818286895752, -8.796710968017578, -18.672121047973633, -13.487174034118652, 12.021316528320312, -12.204855918884277, 4.117443561553955, -10.079228401184082, -16.575223922729492], [-1.3215479850769043, -14.620256423950195, -7.710350513458252, -11.018088340759277, -13.921233177185059, -6.78099250793457, -14.606669425964355, 3.5637032985687256, 9.243422508239746, -13.398735046386719], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.727184295654297, -14.987442970275879, -11.
... [475 more characters in messages.jsonl]
~~~~

### Step 20: Astra

Finishing this pair of candidates on indices 24–31.

```execute
{"networks":["/work/closed_add.npz","/work/contrast_add.npz"],"inputs":{"set":"practice","index":[24,25,26,27,28,29,30,31]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"closed_add__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-2.2557425498962402, -9.289708137512207, -9.383770942687988, -11.633842468261719, -16.39258575439453, 13.013833045959473, -14.803019523620605, 5.846689701080322, -13.616652488708496, -16.39776611328125], [-4.853006839752197, -13.309659957885742, -10.458049774169922, -14.789579391479492, -18.998918533325195, 7.645173072814941, -17.569841384887695, 9.628657341003418, -3.9610891342163086, -15.572234153747559], [-5.7640790939331055, -15.279399871826172, -13.38855266571045, -15.794208526611328, -20.83850860595703, 5.609477519989014, -21.52085304260254, 13.347030639648438, -3.3641629219055176, -15.415544509887695], [-6.302705764770508, -14.791742324829102, -9.002303123474121, -14.686022758483887, -18.277978897094727, -2.7207627296447754, -19.287967681884766, 16.515117645263672, -3.162921905517578, -13.094032287597656], [-3.7747769355773926, -9.629555702209473, -8.063390731811523, -11.393315315246582, -13.794905662536621, 3.785609006881714, -12.464601516723633, 7.993723392486572, -2.4502530097961426, -10.55689525604248], [-5.266539573669434, -13.650199890136719, -8.68105697631836, -13.949431419372559, -15.259969711303711, -0.5402864217758179, -17.682310104370117, 12.193684577941895, -2.8017516136169434, -12.805951118469238]], "contrast_add__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-2.385676383972168, -5.830374717712402, -7.682398796081543, -8.676074981689453, -11.420475959777832, 16.071319580078125, -8.620774269104004, 1.629273772239685, -14.160273551940918, -14.801871299743652], [-4.887352466583252, -11.628111839294434, -9.485236167907715, -13.347261428833008, -16.177471160888672, 9.248294830322266, -14.342041015625, 7.227497577667236, -4.265291213989258, -14.873122215270996], [-5.784272193908691, -14.290726661682129, -12.816581726074219, -14.946192741394043, -19.179628372192383, 6.552039623260498, -19.623050689697266, 11.935257911682129, -3.5430197715759277, -15.004499435424805], [-6.28813362121582, -15.505203247070312, -9.415056228637695, -15.297981262207031, -19.47508430480957, -3.4009480476379395, -20.657485961914062, 17.53390121459961, -3.0338528156280518, -13.390656471252441], [-3.7786993980407715, -9.43750858306
... [485 more characters in messages.jsonl]
~~~~

### Step 21: Astra

Next I’ll compare the frozen learned-feature replacement and unbalanced spatial detector on the same inputs.

```execute
{"networks":["/work/contrast_replace.npz","/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"contrast_replace__outputs": [[-2.9635066986083984, -15.456785202026367, -7.762186527252197, -7.124555587768555, -11.050562858581543, -12.204330444335938, -17.655611038208008, -0.42214706540107727, 9.879650115966797, -17.020795822143555], [-3.711102247238159, -8.226244926452637, -5.038024425506592, -10.573295593261719, -7.887774467468262, 6.443325519561768, -9.36558723449707, 0.5747214555740356, -7.378011703491211, -14.578235626220703], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-5.344184875488281, -16.15110969543457, -9.93986701965332, -15.67324447631836, -19.425432205200195, -4.8013691902160645, -19.918251037597656, 16.206756591796875, 0.12058641016483307, -13.503632545471191], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951815366744995, 2.5775349140167236, -2.7132723331451416, -9.380494117736816, -2.557312488555908, -8.260652542114258, -6.534243106842041, -10.57322883605957], [-0.7591546177864075, -2.2149038314819336, -2.0548300743103027, -1.629277229309082, -2.365144729614258, -1.4533722400665283, -1.0357003211975098, -5.517317771911621, -5.003159999847412, -10.309656143188477]], "shaft_ridge__outputs": [[-4.266253471374512, -10.483003616333008, -5.288635730743408, -11.739603042602539, 2.1010842323303223, -7.9596476554870605, -11.510284423828125, -4.734163761138916, 10.486780166625977, -12.095131874084473], [-3.7423300743103027, -6.707763671875, -4.160778045654297, -9.270307540893555, -5.342029571533203, 7.8902974128723145, -6.451720237731934, -1.5925045013427734, -7.6531596183776855, -13.946053504943848], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-7.022073745727539, -11.276237487792969, -7.33079195022583, -24.270891189575195, -6.431707382202148, -1.1002529859542847, -16.325124740600586, 15.617658615112305, 2.585167407989502, -8.277688980102539], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -
... [480 more characters in messages.jsonl]
~~~~

### Step 22: Astra

Continuing that comparison on practice indices 8–15.

```execute
{"networks":["/work/contrast_replace.npz","/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"contrast_replace__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-4.6388115882873535, -13.209579467773438, -7.763950824737549, -14.883432388305664, -11.765923500061035, 11.693587303161621, -10.989706993103027, 2.5046472549438477, -6.186005115509033, -15.107338905334473], [-4.250848293304443, -7.884120941162109, -12.174755096435547, -11.999566078186035, -14.793896675109863, 20.6737060546875, -10.006007194519043, 0.5161112546920776, -16.923885345458984, -19.59491539001465], [-0.15503761172294617, -7.820923805236816, -3.80930495262146, -6.420865058898926, -7.106718063354492, -5.703883647918701, -3.7168285846710205, -3.5830867290496826, 9.580572128295898, -9.485506057739258], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, -0.2670081853866577, 3.723461866378784, -4.729049205780029, -6.49929141998291, 1.4833719730377197, -11.437788009643555, -3.9629812240600586, -9.438545227050781], [-0.5479898452758789, -17.116533279418945, -6.980199337005615, -9.112167358398438, -11.383259773254395, -9.551851272583008, -16.42205047607422, -6.72113561630249, 13.343744277954102, -18.773754119873047]], "shaft_ridge__outputs": [[-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-6.475926876068115, -15.683294296264648, -5.545234203338623, -43.45504379272461, -18.048492431640625, 6.693563461303711, -32.20001983642578, 33.75746536254883, 9.67332649230957, -17.03856086730957], [-5.154175281524658, -15.534008026123047, -6.502068996429443, -56.477325439453125, -45.25790786743164, 8.752242088317871, -53.760581970214844, 68.65544891357422, 16.72543716430664, -33.06777572631836], [-0.18532228469848633, -5.378005027770996, -2.2934420108795166, -4.35001802444458, -2.8185324668884277, -3.3123562335968018, 1.0684287548065186, -7.194863319396973, 9.161320686340332, -8.541722297668457], [2.2313857078552246, -3.964259624481201, -0.9962050914764404, -4.015446662902832, 1.1291077136993408, -6.256338596343994, 0.3709200620651245, -8.6663236618042, -1.024804949760437, -6.834569931030273], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, 
... [476 more characters in messages.jsonl]
~~~~

### Step 23: Astra

Continuing on practice indices 16–23.

```execute
{"networks":["/work/contrast_replace.npz","/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[16,17,18,19,20,21,22,23]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"contrast_replace__outputs": [[-3.1226253509521484, -15.171157836914062, -9.17439079284668, -19.530311584472656, -14.929972648620605, 11.257096290588379, -13.859158515930176, 5.581385612487793, -9.735605239868164, -16.982576370239258], [-1.3639546632766724, -14.578360557556152, -7.798859119415283, -11.16883659362793, -14.19704532623291, -6.86122465133667, -14.826983451843262, 3.9740567207336426, 9.359000205993652, -13.30324649810791], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.774930000305176, -14.319032669067383, -10.893494606018066, -14.032629013061523, -19.091413497924805, -2.964057207107544, -20.616107940673828, 16.820953369140625, 0.3052469491958618, -13.539896965026855], [-3.1905934810638428, -7.93333101272583, -5.873742580413818, -9.303539276123047, -10.543083190917969, -1.1512432098388672, -9.928847312927246, 10.19459056854248, -1.3221242427825928, -7.814427852630615]], "shaft_ridge__outputs": [[-5.41980504989624, -17.46718406677246, -5.526454448699951, -55.617271423339844, -22.336008071899414, 5.614253044128418, -39.80240249633789, 45.58037567138672, 11.120375633239746, -19.597824096679688], [-1.477661371231079, -8.217072486877441, -4.033857822418213, -5.732839584350586, -3.366981267929077, -0.7448863387107849, -2.5368356704711914, -5.211615085601807, 8.226971626281738, -10.717964172363281], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-7.804540634155273, -8.817146301269531, -8
... [471 more characters in messages.jsonl]
~~~~

### Step 24: Astra

Finishing this pair on practice indices 24–31.

```execute
{"networks":["/work/contrast_replace.npz","/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[24,25,26,27,28,29,30,31]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"contrast_replace__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-2.3828470706939697, -5.968899726867676, -7.762539386749268, -8.794893264770508, -11.65290641784668, 15.93925666809082, -8.886680603027344, 1.8270808458328247, -14.135212898254395, -14.85946273803711], [-4.908940315246582, -12.058548927307129, -9.807147979736328, -13.904277801513672, -17.277576446533203, 8.72545051574707, -15.474579811096191, 8.365828514099121, -4.016154766082764, -15.027379989624023], [-5.837099075317383, -14.211065292358398, -12.993194580078125, -14.943489074707031, -19.633825302124023, 6.4467339515686035, -19.832834243774414, 12.379262924194336, -3.483466148376465, -14.838920593261719], [-6.316549777984619, -14.962624549865723, -9.060202598571777, -15.083793640136719, -18.542272567749023, -2.899500608444214, -19.751333236694336, 16.981321334838867, -2.9975500106811523, -13.171131134033203], [-3.7981135845184326, -9.514355659484863, -8.03063678741455, -11.429157257080078, -13.710679054260254, 3.8481016159057617, -12.384777069091797, 8.046183586120605, -2.3982737064361572, -10.475342750549316], [-5.285869598388672, -13.127303123474121, -8.344154357910156, -13.682044982910156, -14.469161987304688, -0.06886091828346252, -16.821870803833008, 11.7159423828125, -2.7533092498779297, -12.622204780578613]], "shaft_ridge__outputs": [[-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-4.5505828857421875, -17.46870231628418, -1.116735816001892, -77.12345886230469, -51.32554626464844, -1.767959713935852, -73.23069763183594, 98.31015014648438, 32.94659423828125, -31.30897331237793], [-6.841076374053955, -13.579754829406738, -6.0266804695129395, -45.195560455322266, -23.81218719482422, 4.189901351928711, -37.64540100097656, 43.84236526489258, 14.824209213256836, -17.649791717529297], [-7.655096054077148, -15.121086120605469, -6.50126838684082, -51.2658576965332, -29.743906021118164, 1.766823649406433, -45.79810333251953, 57.8871955871582, 21.560348510742188, -20.198453903198242], [-6.958306312561035, -8.868515968322754, -5.815345287322998, -13.446989059448242, -6.343766212463379, 2.6756584644317627, -9.443312644958496, 9.318065643310547, -3.6053807735443115, -9.338994979858398], [-5.368117332458496, -9.590520858764648, -4.7
... [469 more characters in messages.jsonl]
~~~~

### Step 25: Astra

I’ll complete the frozen-candidate comparison with the hybrid on practice indices 0–15.

```execute
{"networks":["/work/hybrid.npz"],"inputs":{"set":"practice","index":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"hybrid__outputs": [[-2.8107471466064453, -13.69194221496582, -5.8993754386901855, -5.509703636169434, -6.323493957519531, -9.932822227478027, -13.196075439453125, -4.446506023406982, 9.52988338470459, -16.871553421020508], [-3.4529294967651367, -12.143211364746094, -6.539957523345947, -13.767593383789062, -12.80526065826416, 3.2621073722839355, -15.84219741821289, 4.682796955108643, -6.749871730804443, -16.735990524291992], [-0.23603570461273193, -4.919275283813477, 6.08868932723999, -4.489394664764404, 1.5976773500442505, -12.927522659301758, 3.775859832763672, -18.930906295776367, -7.811682224273682, -15.650155067443848], [-2.1159772872924805, -5.837067127227783, 1.7509974241256714, -0.6058349609375, 3.753544807434082, -9.362424850463867, 4.329050064086914, -14.817365646362305, -3.9721627235412598, -11.56208610534668], [-5.5345940589904785, -16.777925491333008, -9.51920223236084, -19.05155372619629, -16.55942726135254, -4.855535984039307, -20.902814865112305, 15.97928237915039, 0.5399678349494934, -13.360549926757812], [-2.313586950302124, -4.113950252532959, 3.1841561794281006, -0.6335777640342712, 4.303718566894531, -8.91900634765625, 1.5830929279327393, -13.106945037841797, -4.378212928771973, -10.633810043334961], [-2.798102378845215, 9.643879890441895, -2.951815366744995, 2.5775349140167236, -2.7132723331451416, -9.380494117736816, -2.557312488555908, -8.260652542114258, -6.534243106842041, -10.57322883605957], [-0.6779211163520813, -4.029327392578125, -2.9352309703826904, -3.097899913787842, -5.0070295333862305, -3.0478694438934326, -4.239708423614502, -3.3383712768554688, -4.729310035705566, -11.180366516113281], [-0.3438742160797119, -4.905571937561035, 6.03040075302124, -0.8145008683204651, -2.0681774616241455, -10.857135772705078, 1.445649266242981, -15.937639236450195, -6.670301914215088, -13.349785804748535], [-4.826404094696045, -17.721271514892578, -7.779541969299316, -27.534860610961914, -19.347238540649414, 7.089990139007568, -24.463363647460938, 18.109888076782227, 0.6664107441902161, -18.726232528686523], [-3.5331525802612305, -16.2014217376709, -11.020247459411621, -30.285402297973633, -36.73302459716797, 11.903546333312988, -35.07392120361328, 33.59222412109375, -2.1818039417266846, -30.199317932128906], [-0.19124439358711243, -5.334157943725586, -2.2943661212921143, -4.30612325668335, -2.793463945388794, -3.286583662033081, 1.1279984712600708, -7.2258429527282715, 9.147573471069336, -8.505071640014648], [2.602546453475952, -3.4850215911865234, -0.5301052331924438, -0.918670117855072, 0.4743918478488922, -5.627954959869385, 2.333298921585083, -10.156020164489746, -1.5069477558135986, -7.578150272369385], [-2.2604238986968994, 16.464492797851562, -5.169919490814209, -0.09011326730251312, -1.9923312664031982, -12.941812515258789, -2.9226598739624023, -10.90234375, -11.169413566589355, -13.318377494812012], [1.962398648262024, -0.37152010202407837, -0.2670081853866577, 3.723461866
... [445 more characters in messages.jsonl]
~~~~

### Step 26: Astra

Finishing the hybrid comparison on practice indices 16–31.

```execute
{"networks":["/work/hybrid.npz"],"inputs":{"set":"practice","index":[16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"hybrid__outputs": [[-3.479496479034424, -18.981409072875977, -8.166885375976562, -34.671878814697266, -22.202335357666016, 6.972410678863525, -28.146862030029297, 24.159635543823242, -0.790509819984436, -20.778926849365234], [-1.1833453178405762, -13.457823753356934, -6.242124557495117, -10.101476669311523, -10.4132080078125, -5.158041954040527, -11.522016525268555, 0.7552371025085449, 9.125422477722168, -13.46821403503418], [-2.989266872406006, -6.507880687713623, 6.81306791305542, -8.240254402160645, 0.9908139109611511, -9.959424018859863, 2.564545154571533, -14.743175506591797, -6.4886064529418945, -14.106254577636719], [-0.6682867407798767, -0.29225003719329834, -2.026502847671509, 5.862253189086914, 1.9908746480941772, -4.59357213973999, -1.1810286045074463, -8.892831802368164, -2.923895835876465, -8.838288307189941], [2.8490588665008545, -0.6805248260498047, -1.373201847076416, 1.601581335067749, -2.4487316608428955, -8.452917098999023, 4.876633167266846, -14.272436141967773, -5.212590217590332, -10.689640998840332], [-3.450881004333496, -3.2886829376220703, 2.7830135822296143, -4.668276786804199, 5.509591102600098, -11.284797668457031, 2.130434989929199, -14.355544090270996, -6.481146335601807, -12.754755973815918], [-6.442734718322754, -15.960657119750977, -10.55860710144043, -15.172006607055664, -19.07060432434082, -3.601682186126709, -22.024045944213867, 16.68360137939453, 0.47368139028549194, -15.112339973449707], [-3.7906267642974854, -11.05876350402832, -4.710474491119385, -25.431055068969727, -16.940290451049805, -5.1163201332092285, -24.05898666381836, 29.370988845825195, 8.07765007019043, -10.882965087890625], [-1.5299667119979858, 14.918889999389648, -6.02720308303833, 0.6469091176986694, -3.489062786102295, -11.951896667480469, -2.2576828002929688, -9.937196731567383, -9.598450660705566, -11.839323043823242], [-1.9045504331588745, 7.324071407318115, -2.3034827709198, 2.495420217514038, -1.2322005033493042, -7.30216121673584, -2.343721866607666, -7.346512317657471, -6.216967582702637, -8.983916282653809], [-2.474773406982422, -14.707975387573242, -5.331980228424072, -38.87715148925781, -35.74391174316406, 5.517912864685059, -42.13331604003906, 48.0018424987793, 7.508539199829102, -26.08271598815918], [-5.121230602264404, -16.651521682739258, -9.143410682678223, -28.7033634185791, -25.406646728515625, 3.9412550926208496, -30.402494430541992, 26.733659744262695, 4.543656826019287, -19.317001342773438], [-5.77392578125, -19.17729949951172, -11.14004898071289, -31.44915771484375, -30.377016067504883, 1.2542911767959595, -36.90251541137695, 35.272403717041016, 7.772590637207031, -21.170963287353516], [-6.035283088684082, -16.068944931030273, -8.614113807678223, -15.738776206970215, -18.005090713500977, -3.153367042541504, -20.338308334350586, 16.354482650756836, -2.9539377689361572, -14.382342338562012], [-3.9820127487182617, -12.080479621887207, -7.166121959686279, -21.46578025817871, -
... [441 more characters in messages.jsonl]
~~~~

### Step 27: Astra

I’ll summarize passes 5–18, then compare both frozen spatial candidates across all 200 practice inputs. No thresholds or weights will be adjusted from the measurements.

```python
# WHY: Summarize saved EXECUTE outputs and compare already-built candidates; do not run a network or alter weights.
import numpy as np, json
def collect(passes,key):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[key+"__outputs"] for p in passes])
src=collect(range(5,9),"source")
pred=src.argmax(1)
outs={
"shaft_balanced":collect(range(5,9),"shaft_balanced"),
"closed_add":collect(range(9,13),"closed_add"),
"contrast_add":collect(range(9,13),"contrast_add"),
"contrast_replace":collect(range(13,17),"contrast_replace"),
"shaft_ridge":collect(range(13,17),"shaft_ridge"),
"hybrid":collect([17,18],"hybrid")}
print("Source prediction counts",np.bincount(pred,minlength=10))
for name,out in outs.items():
    p=out.argmax(1)
    changes=np.flatnonzero(p!=pred)
    nonmerged=pred!=5
    nonfoot=~np.isin(pred,[5,7])
    print(name, "changed indices",changes.tolist(),
          "source-5 -> 7",int(np.sum((pred==5)&(p==7))),"/",int(np.sum(pred==5)),
          "agreement source-not-5",float(np.mean(p[nonmerged]==pred[nonmerged])),
          "max logit change source-not-5-or-7",float(np.max(np.abs(out[nonfoot]-src[nonfoot]))))
np.savez("/work/practice_first32.npz",source=src,**outs)
```

> **Reviewer note on this step (code): allowed.** Saved EXECUTE outputs are summarized; no weights are changed.

**Test harness** (ran the program)

~~~~text
Source prediction counts [2 4 3 2 2 9 2 4 4 0]
shaft_balanced changed indices [9, 10, 16, 26, 27, 28, 30] source-5 -> 7 7 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 0.0
closed_add changed indices [1, 27, 28, 30, 31] source-5 -> 7 5 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 8.142451286315918
contrast_add changed indices [28, 30, 31] source-5 -> 7 3 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 12.648595809936523
contrast_replace changed indices [28, 30, 31] source-5 -> 7 3 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 12.715742111206055
shaft_ridge changed indices [9, 10, 16, 26, 27, 28, 30] source-5 -> 7 7 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 10.208246946334839
hybrid changed indices [1, 9, 10, 16, 26, 27, 28, 30, 31] source-5 -> 7 9 / 9 agreement source-not-5 1.0 max logit change source-not-5-or-7 8.985180854797363

[passes left 32 of 50; replies left 63 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 28: Astra

Extending the unchanged source/balanced-spatial comparison to practice indices 32–39.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[32,33,34,35,36,37,38,39]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[3.74410343170166, -10.653356552124023, -1.6808422803878784, -6.547504901885986, -3.5442728996276855, -4.4482598304748535, 0.8516858816146851, -11.861347198486328, 8.891851425170898, -12.88911247253418], [-1.5010792016983032, -2.9373550415039062, 1.2117085456848145, 2.4899752140045166, 3.6546614170074463, -5.585324764251709, 0.822659969329834, -9.817583084106445, -2.270437002182007, -7.894679546356201], [1.6902579069137573, -3.7520604133605957, 3.448408842086792, 0.31692177057266235, 1.3870205879211426, -7.006505966186523, 3.556025981903076, -11.158236503601074, -0.16216209530830383, -9.453588485717773], [-0.9166507720947266, -3.5248799324035645, -4.990420341491699, -3.293978452682495, -8.144765853881836, 8.28416919708252, -4.075523376464844, 0.4807945787906647, -4.6258320808410645, -9.408374786376953], [3.8508801460266113, -5.748000621795654, -0.5051432251930237, 0.4999327063560486, 0.9836422801017761, -9.11154556274414, 6.171178340911865, -13.999164581298828, -2.7222402095794678, -10.825234413146973], [-0.8228762149810791, -8.361616134643555, 0.10658042132854462, -3.423597812652588, 4.905514717102051, -13.809560775756836, 7.932394981384277, -19.640701293945312, -5.474763870239258, -15.882905006408691], [-0.23392879962921143, -6.1789093017578125, 0.6520334482192993, 2.7761728763580322, 3.0538690090179443, -7.38351583480835, 1.6673320531845093, -14.467864036560059, -2.6479945182800293, -11.177292823791504], [-1.686571717262268, -3.8960108757019043, 5.024016857147217, -2.8390820026397705, 1.9148036241531372, -9.581368446350098, 3.4615488052368164, -14.768074989318848, -6.484891891479492, -13.170085906982422]], "shaft_balanced__outputs": [[2.491546630859375, -12.3527193069458, -3.167616128921509, -17.465850830078125, -1.7406340837478638, -6.700422763824463, -6.264204025268555, -6.017359256744385, 10.930065155029297, -10.573221206665039], [-1.5010792016983032, -2.9373550415039062, 1.2117085456848145, 2.4899752140045166, 3.6546614170074463, -5.585324764251709, 0.822659969329834, -9.817583084106445, -2.270437002182007, -7.894679546356201], [1.6902579069137573, -3.7520604133605957, 3.448408842086792, 0.31692177057266235, 1.3870205879211426, -7.006505966186523, 3.556025981903076, -11.158236503601074, -0.16216209530830383, -9.453588485717773], [-1.6787911653518677, -9.219525337219238, -1.0018514394760132, -36.49213790893555, -30.091598510742188, -0.5565022230148315, -36.424800872802734, 50.411949157714844, 19.95943832397461, -18.985004425048828], [3.8508801460266113, -5.748000621795654, -0.5051432251930237, 0.4999327063560486, 0.9836422801017761, -9.11154556274414, 6.171178340911865, -13.999164581298828, -2.7222402095794678, -10.825234413146973], [-0.8228762149810791, -8.361616134643555, 0.10658042132854462, -3.423597812652588, 4.905514717102051, -13.809560775756836, 7.932394981384277, -19.640701293945312, -5.474763870239258, -15.882905006408691], [-0.23392879962921143, -6.1789093017578125
... [479 more characters in messages.jsonl]
~~~~

### Step 29: Astra

Continuing on practice indices 40–47.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[40,41,42,43,44,45,46,47]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-1.3153389692306519, -5.500348091125488, 2.8567559719085693, -3.061159133911133, -0.07651470601558685, -4.907433986663818, 1.1415235996246338, -11.827669143676758, -6.408096790313721, -11.924347877502441], [0.15984869003295898, -4.74397087097168, 6.39557409286499, -3.2394344806671143, 0.5474820137023926, -11.193031311035156, 1.72406005859375, -15.267562866210938, -5.431521415710449, -12.82565689086914], [-7.217203140258789, -7.895398139953613, -5.53265905380249, -9.318364143371582, -8.094091415405273, 2.471588134765625, -7.542359352111816, 8.47667121887207, -3.9907422065734863, -11.139348030090332], [-6.932218551635742, -6.156831741333008, -6.7792181968688965, -7.559722900390625, -6.958231449127197, 3.284259557723999, -7.031734466552734, 7.403691291809082, -0.9716968536376953, -10.083467483520508], [-3.965365409851074, -6.457571983337402, 2.899134397506714, -6.446112632751465, 5.972349643707275, -10.270822525024414, 2.706270694732666, -15.4447603225708, -8.595268249511719, -13.758440017700195], [-5.183091163635254, -5.0531697273254395, 3.6842286586761475, -5.611179351806641, 6.040738582611084, -11.576321601867676, 1.1334590911865234, -15.773336410522461, -6.413362503051758, -15.02644157409668], [-2.702392101287842, 9.125043869018555, -3.624450922012329, 0.47739315032958984, -5.061293125152588, -7.938201427459717, -1.1293175220489502, -7.38616418838501, -3.0588572025299072, -9.197266578674316], [3.5737671852111816, -1.4816092252731323, -1.388273000717163, 1.657651662826538, -1.5986462831497192, -9.092596054077148, 3.801647663116455, -15.868154525756836, -5.773490905761719, -11.612519264221191]], "shaft_balanced__outputs": [[-1.3153389692306519, -5.500348091125488, 2.8567559719085693, -3.061159133911133, -0.07651470601558685, -4.907433986663818, 1.1415235996246338, -11.827669143676758, -6.408096790313721, -11.924347877502441], [0.15984869003295898, -4.74397087097168, 6.39557409286499, -3.2394344806671143, 0.5474820137023926, -11.193031311035156, 1.72406005859375, -15.267562866210938, -5.431521415710449, -12.82565689086914], [-7.217203140258789, -7.895398139953613, -5.53265905380249, -9.318364143371582, -8.094091415405273, 2.471588134765625, -7.542359352111816, 8.47667121887207, -3.9907422065734863, -11.139348030090332], [-7.461877346038818, -7.802168846130371, -6.43493127822876, -17.45692253112793, -10.777758598327637, 0.8464795351028442, -15.61228084564209, 19.096338272094727, 4.532217025756836, -11.288618087768555], [-3.965365409851074, -6.457571983337402, 2.899134397506714, -6.446112632751465, 5.972349643707275, -10.270822525024414, 2.706270694732666, -15.4447603225708, -8.595268249511719, -13.758440017700195], [-5.183091163635254, -5.0531697273254395, 3.6842286586761475, -5.611179351806641, 6.040738582611084, -11.576321601867676, 1.1334590911865234, -15.773336410522461, -6.413362503051758, -15.02644157409668], [-2.702392101287842, 9.125043869018555, -3.624450922012329, 0.4773931
... [447 more characters in messages.jsonl]
~~~~

### Step 30: Astra

Continuing on practice indices 48–55.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[48,49,50,51,52,53,54,55]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-4.307030200958252, -6.481175899505615, 5.186654567718506, -8.396162033081055, 5.2232537269592285, -9.870601654052734, 1.0466607809066772, -16.0721378326416, -6.805635929107666, -14.67554759979248], [-2.119333505630493, -8.093990325927734, -5.903553009033203, -6.305595397949219, -2.6924326419830322, -3.2946908473968506, -6.261955738067627, -5.635715007781982, 11.59702205657959, -13.521185874938965], [-1.6616486310958862, 11.34567642211914, -3.9437904357910156, 1.499305009841919, -1.0758626461029053, -8.823987007141113, -2.3886425495147705, -9.15260124206543, -8.770452499389648, -10.283123970031738], [-1.5832476615905762, 13.260501861572266, -4.877530574798584, 0.10550050437450409, -3.249474048614502, -10.346353530883789, -2.131303071975708, -9.254560470581055, -8.337042808532715, -11.240175247192383], [-1.4319530725479126, -9.058647155761719, -7.1972479820251465, -7.1357421875, -4.949132919311523, -1.1149226427078247, -2.2306177616119385, -7.476611614227295, 13.532198905944824, -12.363377571105957], [-6.036993980407715, -7.151022911071777, -4.263228893280029, -8.317510604858398, -6.606637954711914, 2.9640986919403076, -5.962184906005859, 6.493374347686768, -3.571709156036377, -9.530230522155762], [-2.599172353744507, -7.339162826538086, -4.102850437164307, -7.026967525482178, -2.0555918216705322, 4.427555561065674, -2.5335865020751953, -3.7862417697906494, 0.8822577595710754, -10.440559387207031], [1.119378685951233, -2.651139736175537, 0.39968341588974, 4.879476547241211, 0.5054847002029419, -3.961977243423462, 1.4389780759811401, -11.915376663208008, -3.2548904418945312, -9.036691665649414]], "shaft_balanced__outputs": [[-4.307030200958252, -6.481175899505615, 5.186654567718506, -8.396162033081055, 5.2232537269592285, -9.870601654052734, 1.0466607809066772, -16.0721378326416, -6.805635929107666, -14.67554759979248], [-2.119333505630493, -8.093990325927734, -5.903553009033203, -6.305595397949219, -2.6924326419830322, -3.2946908473968506, -6.261955738067627, -5.635715007781982, 11.59702205657959, -13.521185874938965], [-1.6616486310958862, 11.34567642211914, -3.9437904357910156, 1.499305009841919, -1.0758626461029053, -8.823987007141113, -2.3886425495147705, -9.15260124206543, -8.770452499389648, -10.283123970031738], [-1.5832476615905762, 13.260501861572266, -4.877530574798584, 0.10550050437450409, -3.249474048614502, -10.346353530883789, -2.131303071975708, -9.254560470581055, -8.337042808532715, -11.240175247192383], [-1.4319530725479126, -9.058647155761719, -7.1972479820251465, -7.1357421875, -4.949132919311523, -1.1149226427078247, -2.2306177616119385, -7.476611614227295, 13.532198905944824, -12.363377571105957], [-6.31422233581543, -7.508975982666016, -4.6113691329956055, -10.630560874938965, -6.117616653442383, 2.494745969772339, -7.4279279708862305, 7.6060590744018555, -3.2115862369537354, -8.974833488464355], [-2.599172353744507, -7.339162826538086, -4.102850437164307, -7
... [451 more characters in messages.jsonl]
~~~~

### Step 31: Astra

Continuing on practice indices 56–63.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[56,57,58,59,60,61,62,63]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-6.907594680786133, -6.476217269897461, -4.6400957107543945, -7.925750732421875, -7.308931827545166, 3.7633779048919678, -6.584677696228027, 7.391768932342529, -4.419801235198975, -10.348790168762207], [-0.34176385402679443, -10.456361770629883, -6.622021675109863, -7.814713478088379, -2.5401856899261475, -3.604677200317383, -7.616267204284668, -10.066957473754883, 13.96513843536377, -16.285778045654297], [-1.118331789970398, -7.485864639282227, -7.7778801918029785, -10.569488525390625, -11.674725532531738, 12.68639087677002, -6.754677772521973, 2.8162424564361572, -8.372392654418945, -13.650934219360352], [-2.656486749649048, -7.430075645446777, -7.085576057434082, -9.171952247619629, -9.922015190124512, 10.318269729614258, -5.502528667449951, 3.0097768306732178, -4.500829696655273, -12.033523559570312], [-2.7459044456481934, -3.6254820823669434, 5.903069019317627, -3.3676869869232178, 4.267806053161621, -12.855121612548828, 0.7443252205848694, -16.336605072021484, -4.609757423400879, -13.924858093261719], [-2.500498056411743, -8.834689140319824, 2.998272657394409, -4.89634370803833, 3.4702703952789307, -10.289663314819336, 5.731274604797363, -17.277347564697266, -6.93538236618042, -14.348297119140625], [-0.042454835027456284, -2.0702576637268066, -0.6512019038200378, 7.028583526611328, 0.6496301293373108, -5.681652069091797, 0.3353003263473511, -12.026047706604004, -3.726602077484131, -10.050540924072266], [-2.303114891052246, -4.786175727844238, 0.5695010423660278, -1.291667103767395, 3.2414638996124268, -8.499529838562012, 4.588644981384277, -13.036916732788086, -4.355534076690674, -10.42689037322998]], "shaft_balanced__outputs": [[-7.023266792297363, -6.6255717277526855, -4.785356044769287, -8.890862464904785, -7.104889869689941, 3.567542314529419, -7.196253299713135, 7.856033802032471, -4.269540786743164, -10.117053985595703], [-0.9845993518829346, -11.286381721496582, -7.429287433624268, -13.178202629089355, -1.4062447547912598, -4.693010330200195, -11.015026092529297, -7.486865997314453, 14.800189971923828, -14.99792766571045], [-2.765353202819824, -17.19088363647461, -1.8895975351333618, -67.49052429199219, -46.24046325683594, -2.249091386795044, -61.02363204956055, 84.83499145507812, 31.727245330810547, -28.21466636657715], [-3.8340091705322266, -14.49870777130127, -2.7391817569732666, -50.60848617553711, -35.27786636352539, -0.568283200263977, -45.083900451660156, 62.9431037902832, 24.81982421875, -22.752458572387695], [-2.7459044456481934, -3.6254820823669434, 5.903069019317627, -3.3676869869232178, 4.267806053161621, -12.855121612548828, 0.7443252205848694, -16.336605072021484, -4.609757423400879, -13.924858093261719], [-2.500498056411743, -8.834689140319824, 2.998272657394409, -4.89634370803833, 3.4702703952789307, -10.289663314819336, 5.731274604797363, -17.277347564697266, -6.93538236618042, -14.348297119140625], [-0.042454835027456284, -2.0702576637268066, -0.6512
... [467 more characters in messages.jsonl]
~~~~

### Step 32: Astra

Continuing on practice indices 64–71.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[64,65,66,67,68,69,70,71]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-6.68760871887207, -5.928290367126465, -5.798313617706299, -5.501192092895508, -6.703828811645508, 2.3980517387390137, -5.436182022094727, 5.789069652557373, -0.45825499296188354, -9.706584930419922], [-6.93646240234375, -6.461264610290527, -4.168970108032227, -6.794445037841797, -6.759269714355469, 1.6502782106399536, -6.529562473297119, 7.162524700164795, -2.759525775909424, -9.986274719238281], [-0.17041927576065063, -3.769867420196533, -0.869503378868103, -5.500874042510986, -1.9307867288589478, 3.725898027420044, -0.012269474565982819, -0.7792531251907349, -3.903247833251953, -5.0858893394470215], [-4.326094627380371, -7.6001715660095215, -7.429367542266846, -10.450593948364258, -9.437047958374023, 14.47161865234375, -6.856629848480225, 1.0846573114395142, -8.393417358398438, -12.526296615600586], [-2.001359224319458, -3.3861966133117676, 5.980828762054443, -4.15468692779541, 1.9000650644302368, -9.83634090423584, 1.0280154943466187, -13.549225807189941, -7.462272644042969, -12.523159980773926], [7.669710636138916, -7.71073055267334, 1.8505209684371948, -0.09836573898792267, -5.48250675201416, -14.79705810546875, 4.438619613647461, -23.293500900268555, -5.485427379608154, -17.15241813659668], [0.8707032203674316, -1.7277642488479614, 0.04816223680973053, 1.6095529794692993, 0.7796614766120911, -4.926540851593018, 2.737231731414795, -7.973571300506592, -1.6082144975662231, -6.4029412269592285], [-1.1034215688705444, -3.241197109222412, 0.6273921728134155, 5.733199119567871, 2.323646306991577, -4.991805076599121, 0.601270318031311, -11.97292709350586, -2.196331739425659, -9.708497047424316]], "shaft_balanced__outputs": [[-6.68760871887207, -5.928290367126465, -5.798313617706299, -5.501192092895508, -6.703828811645508, 2.3980517387390137, -5.436182022094727, 5.789069652557373, -0.45825499296188354, -9.706584930419922], [-6.93646240234375, -6.461264610290527, -4.168970108032227, -6.794445037841797, -6.759269714355469, 1.6502782106399536, -6.529562473297119, 7.162524700164795, -2.759525775909424, -9.986274719238281], [-1.4102325439453125, -6.739751815795898, -0.9890737533569336, -23.645627975463867, -6.513009548187256, -0.5675168037414551, -14.797998428344727, 17.819517135620117, 4.564855098724365, -5.829108238220215], [-4.794673919677734, -12.589498519897461, -3.4147064685821533, -39.34041976928711, -30.288454055786133, 6.650926113128662, -35.69224548339844, 46.59098434448242, 14.176197052001953, -21.921968460083008], [-2.001359224319458, -3.3861966133117676, 5.980828762054443, -4.15468692779541, 1.9000650644302368, -9.83634090423584, 1.0280154943466187, -13.549225807189941, -7.462272644042969, -12.523159980773926], [7.632843971252441, -7.7583327293396, 1.8042240142822266, -0.40596407651901245, -5.41747522354126, -14.859474182128906, 4.243699550628662, -23.145532608032227, -5.437536716461182, -17.078561782836914], [0.8707032203674316, -1.7277642488479614, 0.04816223680973053, 1.6
... [448 more characters in messages.jsonl]
~~~~

### Step 33: Astra

Continuing on practice indices 72–79.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[72,73,74,75,76,77,78,79]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.877443313598633, -8.055784225463867, 4.9820356369018555, -4.146365642547607, 6.670808792114258, -11.668577194213867, 0.1857486069202423, -19.43630027770996, -1.1094200611114502, -15.138662338256836], [-4.115869045257568, -6.714667797088623, -5.1857686042785645, -8.015523910522461, -6.349050521850586, 8.70851993560791, -5.512948989868164, 2.8964953422546387, -3.388110637664795, -9.007290840148926], [4.2886481285095215, -6.107221603393555, 1.186163306236267, -1.1753954887390137, 0.1627131551504135, -10.598878860473633, 6.741167068481445, -15.367753982543945, -3.165905714035034, -12.255252838134766], [-0.4252176582813263, -4.480769157409668, -2.108687400817871, -4.094967842102051, -2.0750679969787598, -2.250945806503296, 0.643268346786499, -6.208529949188232, 7.705191135406494, -7.729491233825684], [-5.9523234367370605, -8.761030197143555, -5.632566928863525, -9.687166213989258, -7.908851623535156, 1.7719446420669556, -6.9862775802612305, 7.56994104385376, -3.1650352478027344, -10.898746490478516], [0.36247098445892334, -6.903987884521484, -2.6975200176239014, -7.931074142456055, -5.162352561950684, -0.030868422240018845, 1.721238136291504, -6.217609882354736, 7.721581935882568, -9.30069637298584], [0.18422138690948486, -1.3348649740219116, -1.6987090110778809, 5.1111297607421875, -0.18371130526065826, -4.495461940765381, -1.0396902561187744, -9.377142906188965, -2.001426935195923, -9.225533485412598], [-0.5568554401397705, -6.347994804382324, 5.1085686683654785, -3.50110125541687, 1.673289179801941, -7.1403069496154785, 1.950315237045288, -13.308192253112793, -4.616944789886475, -10.454136848449707]], "shaft_balanced__outputs": [[-2.877443313598633, -8.055784225463867, 4.9820356369018555, -4.146365642547607, 6.670808792114258, -11.668577194213867, 0.1857486069202423, -19.43630027770996, -1.1094200611114502, -15.138662338256836], [-5.628769397735596, -10.802776336669922, -4.844459533691406, -32.80101013183594, -14.235100746154785, 2.725592851638794, -26.34537696838379, 30.209529876708984, 9.269699096679688, -11.00806999206543], [4.2886481285095215, -6.107221603393555, 1.186163306236267, -1.1753954887390137, 0.1627131551504135, -10.598878860473633, 6.741167068481445, -15.367753982543945, -3.165905714035034, -12.255252838134766], [-0.4252176582813263, -4.480769157409668, -2.108687400817871, -4.094967842102051, -2.0750679969787598, -2.250945806503296, 0.643268346786499, -6.208529949188232, 7.705191135406494, -7.729491233825684], [-5.9935407638549805, -8.814249038696289, -5.684326648712158, -10.031061172485352, -7.836145401000977, 1.7021628618240356, -7.204198837280273, 7.735371112823486, -3.1114938259124756, -10.816171646118164], [0.36247098445892334, -6.903987884521484, -2.6975200176239014, -7.931074142456055, -5.162352561950684, -0.030868422240018845, 1.721238136291504, -6.217609882354736, 7.721581935882568, -9.30069637298584], [0.18422138690948486, -1.3348649740219116, -1.69870901
... [466 more characters in messages.jsonl]
~~~~

### Step 34: Astra

Continuing on practice indices 80–87.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[80,81,82,83,84,85,86,87]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-5.041831970214844, -7.501956939697266, 3.9971935749053955, -8.995965957641602, 7.425766944885254, -13.108569145202637, 1.8181796073913574, -19.2232608795166, -9.638792991638184, -17.273818969726562], [-6.9483842849731445, -12.874471664428711, -4.21781587600708, -13.421770095825195, -5.401290416717529, 9.858882904052734, -4.144649982452393, -3.0833194255828857, -7.175573825836182, -16.26252555847168], [-3.6365485191345215, -5.626160621643066, 2.1314780712127686, -2.6515753269195557, 3.12106990814209, -7.137223720550537, 2.6077706813812256, -10.846696853637695, -3.1599631309509277, -9.590937614440918], [-4.654181480407715, -7.083831787109375, -2.6357669830322266, -7.7701921463012695, -2.576256036758423, 6.937585830688477, -4.509714126586914, -3.2212746143341064, -8.390893936157227, -13.400940895080566], [1.0570086240768433, -3.826350212097168, 1.5460842847824097, 0.2994760274887085, -1.6888837814331055, -7.148266315460205, 2.599362850189209, -10.41948127746582, -0.7617967128753662, -8.82926082611084], [4.790295600891113, -4.421771049499512, -0.4344175457954407, 0.559310793876648, -1.973418951034546, -9.282417297363281, 2.240532875061035, -12.253263473510742, -2.340538263320923, -9.938849449157715], [-1.1476291418075562, -0.28412139415740967, -2.4242916107177734, 5.84921932220459, -1.2609810829162598, -3.7676069736480713, -1.9508435726165771, -8.742888450622559, -2.5848429203033447, -9.234319686889648], [-1.0915125608444214, 11.566567420959473, -4.159811496734619, 1.4224015474319458, -2.084261178970337, -9.170339584350586, -1.6864218711853027, -10.146812438964844, -8.614802360534668, -10.662595748901367]], "shaft_balanced__outputs": [[-5.041831970214844, -7.501956939697266, 3.9971935749053955, -8.995965957641602, 7.425766944885254, -13.108569145202637, 1.8181796073913574, -19.2232608795166, -9.638792991638184, -17.273818969726562], [-6.961697578430176, -13.432849884033203, -3.6663405895233154, -16.616350173950195, -8.053679466247559, 8.968900680541992, -7.468626976013184, 2.355153799057007, -4.447478771209717, -17.511505126953125], [-3.6365485191345215, -5.626160621643066, 2.1314780712127686, -2.6515753269195557, 3.12106990814209, -7.137223720550537, 2.6077706813812256, -10.846696853637695, -3.1599631309509277, -9.590937614440918], [-4.654181480407715, -7.083831787109375, -2.6357669830322266, -7.7701921463012695, -2.576256036758423, 6.937585830688477, -4.509714126586914, -3.2212746143341064, -8.390893936157227, -13.400940895080566], [-0.06358230113983154, -5.273242950439453, 0.1388573795557022, -9.050165176391602, 0.28780338168144226, -9.045451164245605, -3.3253586292266846, -5.9218621253967285, 0.6938660740852356, -6.584277153015137], [4.790295600891113, -4.421771049499512, -0.4344175457954407, 0.559310793876648, -1.973418951034546, -9.282417297363281, 2.240532875061035, -12.253263473510742, -2.340538263320923, -9.938849449157715], [-1.1476291418075562, -0.28412139415740967, -2.424
... [473 more characters in messages.jsonl]
~~~~

### Step 35: Astra

Continuing on practice indices 88–95.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[88,89,90,91,92,93,94,95]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.748373031616211, -4.691172122955322, -3.894230604171753, -5.096676349639893, -4.843661785125732, 6.134108066558838, -2.7537882328033447, 1.6272916793823242, -2.4403016567230225, -6.156393527984619], [1.3157422542572021, -1.9826544523239136, -1.3986907005310059, 5.872420310974121, -2.114020586013794, -4.825148582458496, 1.3735162019729614, -11.304763793945312, -4.385974884033203, -9.786940574645996], [-2.8361339569091797, -8.1622896194458, -4.116469860076904, -10.018768310546875, -4.667235374450684, 9.948387145996094, -7.629218578338623, -5.085251808166504, -9.422616958618164, -15.783087730407715], [1.4804918766021729, -10.743656158447266, -6.844038963317871, -13.528115272521973, -12.307917594909668, 12.966645240783691, -5.797433376312256, 1.2866991758346558, -7.964363098144531, -15.8359375], [-4.097415447235107, -6.111400604248047, 6.063803195953369, -4.938170433044434, 4.027080535888672, -10.425786018371582, 1.453787088394165, -15.49251937866211, -6.290073394775391, -13.926885604858398], [-4.4203009605407715, -3.950434684753418, -6.692054271697998, -5.933067321777344, -9.68709659576416, 13.907098770141602, -6.687387466430664, 1.8994005918502808, -13.79666805267334, -11.985617637634277], [-3.6072680950164795, -7.668740749359131, -3.2781574726104736, -8.826262474060059, -5.686899185180664, 9.327917098999023, -4.312817096710205, 2.8927865028381348, -3.8553943634033203, -9.85712718963623], [-3.3295576572418213, -7.215522766113281, -3.3788750171661377, -5.486975193023682, -4.420100212097168, 2.475938081741333, -1.8857202529907227, -2.107563018798828, 2.19929838180542, -9.26740550994873]], "shaft_balanced__outputs": [[-3.1235432624816895, -7.444439888000488, -1.9832874536514282, -21.154043197631836, -15.400103569030762, 1.8623064756393433, -18.377574920654297, 25.7091007232666, 9.411707878112793, -10.752787590026855], [1.3157422542572021, -1.9826544523239136, -1.3986907005310059, 5.872420310974121, -2.114020586013794, -4.825148582458496, 1.3735162019729614, -11.304763793945312, -4.385974884033203, -9.786940574645996], [-2.8361339569091797, -8.1622896194458, -4.116469860076904, -10.018768310546875, -4.667235374450684, 9.948387145996094, -7.629218578338623, -5.085251808166504, -9.422616958618164, -15.783087730407715], [-0.4461323022842407, -20.95410919189453, -1.1552520990371704, -73.60479736328125, -47.09450912475586, -2.673689126968384, -62.41290283203125, 85.86466979980469, 33.22186279296875, -30.179929733276367], [-4.097415447235107, -6.111400604248047, 6.063803195953369, -4.938170433044434, 4.027080535888672, -10.425786018371582, 1.453787088394165, -15.49251937866211, -6.290073394775391, -13.926885604858398], [-5.269505023956299, -11.113686561584473, -1.3889511823654175, -47.584747314453125, -38.185970306396484, 2.7452552318573, -47.65032196044922, 65.67464447021484, 17.694847106933594, -24.58456039428711], [-4.492215156555176, -12.463838577270508, -0.5547272562980652, -37.020290
... [442 more characters in messages.jsonl]
~~~~

### Step 36: Astra

Continuing on practice indices 96–103.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[96,97,98,99,100,101,102,103]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.1924967765808105, -8.096363067626953, 3.715053081512451, -5.183222770690918, 2.8256547451019287, -7.30559778213501, 3.1378254890441895, -13.905964851379395, -5.721532821655273, -11.534062385559082], [-1.3539117574691772, -7.777717590332031, -3.9354445934295654, -4.561949729919434, -4.417523384094238, -0.32950857281684875, -0.7175207138061523, -5.001025199890137, 8.03683853149414, -8.697447776794434], [1.315084457397461, 0.3714240789413452, -0.7113669514656067, -1.5519802570343018, -2.1525931358337402, -4.6284003257751465, 2.187199115753174, -6.9951629638671875, -0.44159889221191406, -5.001049518585205], [-5.645487308502197, -6.893100261688232, -7.55829381942749, -7.483890056610107, -7.791575908660889, 8.497345924377441, -6.023033142089844, 1.9263337850570679, -1.4926847219467163, -9.836167335510254], [-1.968488335609436, 9.924991607666016, -2.175286293029785, 0.5623133182525635, 0.1111331433057785, -12.902225494384766, -1.4779847860336304, -10.710962295532227, -8.14019775390625, -11.870803833007812], [0.46694374084472656, -3.9387011528015137, -0.33599770069122314, 6.039990425109863, 0.06730379164218903, -8.015141487121582, 0.22248011827468872, -13.085132598876953, -2.650113344192505, -9.75771713256836], [-3.0377304553985596, -3.0428333282470703, -4.850767612457275, -3.556558847427368, -7.255094528198242, 8.86284065246582, -4.539176940917969, 1.3778645992279053, -6.635667324066162, -7.736971378326416], [-1.1302134990692139, -4.816551685333252, 0.47046321630477905, -1.7167112827301025, -0.2558324635028839, -2.1676416397094727, 0.4919537901878357, -4.974178314208984, 3.2404959201812744, -6.290350914001465]], "shaft_balanced__outputs": [[-2.1924967765808105, -8.096363067626953, 3.715053081512451, -5.183222770690918, 2.8256547451019287, -7.30559778213501, 3.1378254890441895, -13.905964851379395, -5.721532821655273, -11.534062385559082], [-1.3539117574691772, -7.777717590332031, -3.9354445934295654, -4.561949729919434, -4.417523384094238, -0.32950857281684875, -0.7175207138061523, -5.001025199890137, 8.03683853149414, -8.697447776794434], [1.315084457397461, 0.3714240789413452, -0.7113669514656067, -1.5519802570343018, -2.1525931358337402, -4.6284003257751465, 2.187199115753174, -6.9951629638671875, -0.44159889221191406, -5.001049518585205], [-6.900655269622803, -9.631843566894531, -7.960636615753174, -24.326845169067383, -11.105822563171387, 4.580195426940918, -19.381153106689453, 18.089513778686523, 5.738277435302734, -9.957061767578125], [-1.968488335609436, 9.924991607666016, -2.175286293029785, 0.5623133182525635, 0.1111331433057785, -12.902225494384766, -1.4779847860336304, -10.710962295532227, -8.14019775390625, -11.870803833007812], [0.46694374084472656, -3.9387011528015137, -0.33599770069122314, 6.039990425109863, 0.06730379164218903, -8.015141487121582, 0.22248011827468872, -13.085132598876953, -2.650113344192505, -9.75771713256836], [-3.1849098205566406, -8.249677658081055
... [482 more characters in messages.jsonl]
~~~~

### Step 37: Astra

Continuing on practice indices 104–111. True subclass labels remain unavailable, so the label-5 changes are still only descriptive.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[104,105,106,107,108,109,110,111]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.6236507892608643, -5.196900844573975, -2.3846023082733154, -6.244042873382568, -7.905031204223633, 8.798480987548828, -5.596684455871582, -0.6257685422897339, -6.2868332862854, -9.834402084350586], [2.2032599449157715, -3.8117008209228516, -0.6548688411712646, 1.1746575832366943, -1.474648118019104, -5.736430644989014, 0.4166749119758606, -10.74348258972168, 0.49342069029808044, -10.392595291137695], [-3.87609601020813, -4.43991756439209, 2.468258857727051, -3.746159553527832, 7.2523980140686035, -10.841085433959961, 0.16178971529006958, -15.169037818908691, -2.220597267150879, -13.680464744567871], [7.566536903381348, -4.946724891662598, -2.39851450920105, -2.277510404586792, -5.853196144104004, -13.386431694030762, 2.211451292037964, -17.96856117248535, -3.186509847640991, -13.911904335021973], [-1.431026816368103, -5.4850969314575195, 4.359756946563721, -5.436379909515381, 2.6218059062957764, -9.806715965270996, 3.4172019958496094, -15.913410186767578, -7.3914408683776855, -13.53004264831543], [5.198734760284424, -5.454763412475586, 0.7130002379417419, -0.7150847911834717, -3.5952346324920654, -9.554935455322266, 2.1749563217163086, -13.061115264892578, -2.2646780014038086, -11.036797523498535], [-0.9329407215118408, 8.69285774230957, -4.2255964279174805, 1.2462719678878784, -1.5619641542434692, -10.483280181884766, -1.8540303707122803, -9.057637214660645, -6.02287483215332, -10.557619094848633], [-1.8192307949066162, -6.700677871704102, -3.09576416015625, -9.853185653686523, -5.052799701690674, 10.100635528564453, -3.866107225418091, 1.6068520545959473, -9.470674514770508, -10.910492897033691]], "shaft_balanced__outputs": [[-2.6247453689575195, -6.570606231689453, -0.9452006816864014, -14.072019577026367, -14.688332557678223, 6.597048282623291, -13.852614402770996, 13.033502578735352, 0.5883870124816895, -13.066898345947266], [2.2032599449157715, -3.8117008209228516, -0.6548688411712646, 1.1746575832366943, -1.474648118019104, -5.736430644989014, 0.4166749119758606, -10.74348258972168, 0.49342069029808044, -10.392595291137695], [-3.87609601020813, -4.43991756439209, 2.468258857727051, -3.746159553527832, 7.2523980140686035, -10.841085433959961, 0.16178971529006958, -15.169037818908691, -2.220597267150879, -13.680464744567871], [7.566536903381348, -4.946724891662598, -2.39851450920105, -2.277510404586792, -5.853196144104004, -13.386431694030762, 2.211451292037964, -17.96856117248535, -3.186509847640991, -13.911904335021973], [-1.431026816368103, -5.4850969314575195, 4.359756946563721, -5.436379909515381, 2.6218059062957764, -9.806715965270996, 3.4172019958496094, -15.913410186767578, -7.3914408683776855, -13.53004264831543], [5.198734760284424, -5.454763412475586, 0.7130002379417419, -0.7150847911834717, -3.5952346324920654, -9.554935455322266, 2.1749563217163086, -13.061115264892578, -2.2646780014038086, -11.036797523498535], [-0.9329407215118408, 8.69285774230957, -4.22559
... [469 more characters in messages.jsonl]
~~~~

### Step 38: Astra

Continuing on practice indices 112–119.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[112,113,114,115,116,117,118,119]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[7.553906440734863, -4.980395793914795, 1.3229821920394897, -1.695333480834961, -1.890060305595398, -14.526012420654297, 1.8900094032287598, -19.497983932495117, -5.462427139282227, -14.589804649353027], [-6.276135444641113, -6.4269280433654785, -6.23600959777832, -7.601009368896484, -7.614794731140137, 2.295454263687134, -6.32666015625, 7.988429546356201, -1.600510597229004, -10.374035835266113], [4.027489185333252, -2.2194032669067383, -0.11857625842094421, 0.6144419312477112, -2.564338207244873, -4.833584308624268, 2.6061034202575684, -10.927262306213379, -3.3358378410339355, -8.1340913772583], [-0.8777727484703064, -5.775324821472168, -5.124118328094482, -6.6682963371276855, -7.180246353149414, 7.598794937133789, -5.761923789978027, 0.3950827419757843, -4.2847371101379395, -9.0191650390625], [4.27738094329834, -3.742854118347168, 0.5792368054389954, 0.21591781079769135, -1.4214839935302734, -6.632395267486572, 4.377096652984619, -13.699834823608398, -4.927221775054932, -10.485391616821289], [1.9670239686965942, -5.211190223693848, 0.22476977109909058, 1.8885259628295898, -1.5271941423416138, -4.239386081695557, 1.7200576066970825, -10.670892715454102, 0.1288887858390808, -8.317110061645508], [-0.6885096430778503, -2.5071778297424316, -1.59136164188385, -4.975937366485596, -1.9602307081222534, -3.72687029838562, -1.3116358518600464, -7.692214488983154, 7.289987087249756, -8.34361457824707], [-0.9785082340240479, -1.1401143074035645, -0.762798011302948, 9.012198448181152, 1.5132850408554077, -6.442119121551514, -0.2778024673461914, -13.680726051330566, -6.265980243682861, -12.392250061035156]], "shaft_balanced__outputs": [[7.553906440734863, -4.980395793914795, 1.3229821920394897, -1.695333480834961, -1.890060305595398, -14.526012420654297, 1.8900094032287598, -19.497983932495117, -5.462427139282227, -14.589804649353027], [-6.276135444641113, -6.4269280433654785, -6.23600959777832, -7.601009368896484, -7.614794731140137, 2.295454263687134, -6.32666015625, 7.988429546356201, -1.600510597229004, -10.374035835266113], [4.027489185333252, -2.2194032669067383, -0.11857625842094421, 0.6144419312477112, -2.564338207244873, -4.833584308624268, 2.6061034202575684, -10.927262306213379, -3.3358378410339355, -8.1340913772583], [-0.761898934841156, -7.491004943847656, -3.020223617553711, -16.32930564880371, -16.607500076293945, 4.8051838874816895, -16.363327026367188, 18.490467071533203, 4.907983779907227, -13.64806842803955], [4.27738094329834, -3.742854118347168, 0.5792368054389954, 0.21591781079769135, -1.4214839935302734, -6.632395267486572, 4.377096652984619, -13.699834823608398, -4.927221775054932, -10.485391616821289], [1.9670239686965942, -5.211190223693848, 0.22476977109909058, 1.8885259628295898, -1.5271941423416138, -4.239386081695557, 1.7200576066970825, -10.670892715454102, 0.1288887858390808, -8.317110061645508], [-0.6885096430778503, -2.5071778297424316, -1.59136164188385, -4.9
... [451 more characters in messages.jsonl]
~~~~

### Step 39: Astra

Continuing on practice indices 120–127.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[120,121,122,123,124,125,126,127]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-3.794935464859009, -8.348160743713379, 2.8213255405426025, -5.4288177490234375, 4.1541008949279785, -12.241327285766602, 7.679973602294922, -19.6038761138916, -7.97950553894043, -15.47999382019043], [-3.9654393196105957, -9.792675018310547, -2.6092498302459717, -12.563484191894531, -3.8680946826934814, 8.828893661499023, -3.8797848224639893, -0.25295212864875793, -6.779744625091553, -11.864262580871582], [-5.222493648529053, -4.337833404541016, 5.897532939910889, -7.132343292236328, 6.8318986892700195, -15.587804794311523, 1.8683722019195557, -21.096233367919922, -9.562582969665527, -18.734899520874023], [-3.0638139247894287, -5.839289665222168, 3.7511484622955322, -2.041691541671753, 6.234688758850098, -11.412799835205078, 1.6336615085601807, -16.41695785522461, -4.194820404052734, -12.904143333435059], [-3.1363329887390137, -7.92999267578125, 1.3158997297286987, -4.350379467010498, 5.0272345542907715, -11.626348495483398, 7.019237518310547, -18.199499130249023, -6.477533340454102, -14.703641891479492], [3.051429510116577, -1.4280834197998047, -1.2565547227859497, 0.30378007888793945, -3.9767186641693115, -8.066201210021973, 1.993889570236206, -11.420534133911133, -2.8223984241485596, -8.480329513549805], [-4.638567924499512, -2.285945415496826, -2.5605266094207764, -2.543278217315674, -3.9021613597869873, 0.7748276591300964, -2.631964683532715, 3.761913299560547, -1.908661127090454, -6.36968994140625], [-0.7985290288925171, -7.220515251159668, -4.9708147048950195, -6.0242719650268555, -4.519978046417236, -1.1568890810012817, -0.3119511604309082, -7.286906719207764, 11.237237930297852, -10.174581527709961]], "shaft_balanced__outputs": [[-3.794935464859009, -8.348160743713379, 2.8213255405426025, -5.4288177490234375, 4.1541008949279785, -12.241327285766602, 7.679973602294922, -19.6038761138916, -7.97950553894043, -15.47999382019043], [-4.830278396606445, -12.189807891845703, -2.350944757461548, -27.074899673461914, -8.673724174499512, 5.312314510345459, -16.150373458862305, 15.959301948547363, 0.7575122117996216, -13.149877548217773], [-5.222493648529053, -4.337833404541016, 5.897532939910889, -7.132343292236328, 6.8318986892700195, -15.587804794311523, 1.8683722019195557, -21.096233367919922, -9.562582969665527, -18.734899520874023], [-3.0638139247894287, -5.839289665222168, 3.7511484622955322, -2.041691541671753, 6.234688758850098, -11.412799835205078, 1.6336615085601807, -16.41695785522461, -4.194820404052734, -12.904143333435059], [-3.1363329887390137, -7.92999267578125, 1.3158997297286987, -4.350379467010498, 5.0272345542907715, -11.626348495483398, 7.019237518310547, -18.199499130249023, -6.477533340454102, -14.703641891479492], [3.051429510116577, -1.4280834197998047, -1.2565547227859497, 0.30378007888793945, -3.9767186641693115, -8.066201210021973, 1.993889570236206, -11.420534133911133, -2.8223984241485596, -8.480329513549805], [-4.618038177490234, -2.839583396911621, -1
... [478 more characters in messages.jsonl]
~~~~

### Step 40: Astra

Continuing on practice indices 128–135.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[128,129,130,131,132,133,134,135]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-3.9040732383728027, -10.381478309631348, -3.576033353805542, -11.878523826599121, -3.2701733112335205, 7.796284198760986, -5.5126190185546875, -2.276947021484375, -6.037958145141602, -13.738846778869629], [-3.058396100997925, -5.8520002365112305, -6.431224346160889, -7.027350902557373, -9.7952299118042, 10.909879684448242, -4.862356185913086, 0.44673970341682434, -4.80242395401001, -10.659668922424316], [-2.7897324562072754, -11.227941513061523, -8.10641860961914, -8.190980911254883, -6.8116455078125, -0.8066725134849548, -3.0998435020446777, -6.910428524017334, 14.6649751663208, -13.724841117858887], [4.353229522705078, -6.067364692687988, 1.112838864326477, 0.015955373644828796, -3.624737024307251, -10.461618423461914, 3.150588035583496, -15.148000717163086, -2.8505396842956543, -11.687395095825195], [-3.5829479694366455, -6.077167510986328, -6.637040615081787, -7.830408573150635, -9.795376777648926, 8.847296714782715, -5.848428726196289, 4.8893351554870605, -4.828694820404053, -10.423338890075684], [-2.455604076385498, 18.510892868041992, -6.137486934661865, -0.497378945350647, -2.970540761947632, -15.577165603637695, -3.2604708671569824, -12.052555084228516, -12.297152519226074, -15.282194137573242], [-2.719200372695923, -2.300853729248047, -6.229053974151611, -4.940390110015869, -8.578787803649902, 12.21990966796875, -6.386563301086426, 2.026181697845459, -13.183525085449219, -10.630905151367188], [-6.318078994750977, -6.603489875793457, -3.7928993701934814, -8.222267150878906, -7.354104042053223, 2.4860899448394775, -5.818353652954102, 6.934452533721924, -4.745344161987305, -10.37209415435791]], "shaft_balanced__outputs": [[-3.9040732383728027, -10.381478309631348, -3.576033353805542, -11.878523826599121, -3.2701733112335205, 7.796284198760986, -5.5126190185546875, -2.276947021484375, -6.037958145141602, -13.738846778869629], [-2.909806728363037, -8.478939056396484, -3.2851598262786865, -21.84811782836914, -23.99473762512207, 6.643336772918701, -21.023178100585938, 27.898550033569336, 9.123876571655273, -17.601654052734375], [-2.7897324562072754, -11.227941513061523, -8.10641860961914, -8.190980911254883, -6.8116455078125, -0.8066725134849548, -3.0998435020446777, -6.910428524017334, 14.6649751663208, -13.724841117858887], [3.7373926639556885, -6.862525463104248, 0.33947741985321045, -5.122272491455078, -2.5384202003479004, -11.504242897033691, -0.10542655736207962, -12.67626953125, -2.050560235977173, -10.453633308410645], [-4.527665138244629, -12.113109588623047, -2.766928195953369, -43.15331268310547, -31.942060470581055, -0.4716707766056061, -39.79759979248047, 56.60359573364258, 20.52246856689453, -19.88300895690918], [-2.455604076385498, 18.510892868041992, -6.137486934661865, -0.497378945350647, -2.970540761947632, -15.577165603637695, -3.2604708671569824, -12.052555084228516, -12.297152519226074, -15.282194137573242], [-3.6691136360168457, -9.849559783935547, -0.784
... [467 more characters in messages.jsonl]
~~~~

### Step 41: Astra

Continuing on practice indices 136–143.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[136,137,138,139,140,141,142,143]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-0.9701498746871948, -2.922330856323242, 4.997241497039795, -1.0890381336212158, 3.370651960372925, -7.977968692779541, -1.0134304761886597, -13.371225357055664, -3.0185298919677734, -9.53455638885498], [-1.4414697885513306, 17.200956344604492, -6.644848346710205, -0.30423271656036377, -3.228278398513794, -14.187944412231445, -2.4769036769866943, -11.670724868774414, -11.411507606506348, -14.103585243225098], [0.9269134998321533, -0.5972818732261658, 4.636804103851318, -0.23565547168254852, -2.1765153408050537, -11.038064956665039, 0.35633474588394165, -13.123885154724121, -3.595677614212036, -10.930164337158203], [-0.9201304912567139, -10.95157527923584, -4.646256923675537, -5.840486526489258, -3.3169150352478027, -5.521892070770264, -7.822408676147461, -10.532028198242188, 12.456711769104004, -16.085641860961914], [6.669806480407715, -4.763637542724609, 0.648655891418457, 0.888231098651886, -5.975643157958984, -10.935466766357422, 2.379319667816162, -18.69259262084961, -4.98872184753418, -13.155692100524902], [-2.251880645751953, 14.858161926269531, -4.478455543518066, 0.7152479290962219, -1.9579026699066162, -12.680889129638672, -2.774160861968994, -11.301044464111328, -10.370295524597168, -12.69566822052002], [-1.8843380212783813, -7.505263328552246, 6.298031330108643, -7.457398891448975, 5.188072681427002, -10.575760841369629, 1.6950173377990723, -18.73828887939453, -9.540029525756836, -15.18399715423584], [-1.404753565788269, -7.542545318603516, -3.455561637878418, -5.118461608886719, -4.712042808532715, -0.64052814245224, -0.7189466953277588, -2.735989570617676, 6.845315456390381, -7.5302886962890625]], "shaft_balanced__outputs": [[-0.9701498746871948, -2.922330856323242, 4.997241497039795, -1.0890381336212158, 3.370651960372925, -7.977968692779541, -1.0134304761886597, -13.371225357055664, -3.0185298919677734, -9.53455638885498], [-1.4414697885513306, 17.200956344604492, -6.644848346710205, -0.30423271656036377, -3.228278398513794, -14.187944412231445, -2.4769036769866943, -11.670724868774414, -11.411507606506348, -14.103585243225098], [0.9269134998321533, -0.5972818732261658, 4.636804103851318, -0.23565547168254852, -2.1765153408050537, -11.038064956665039, 0.35633474588394165, -13.123885154724121, -3.595677614212036, -10.930164337158203], [-0.9201304912567139, -10.95157527923584, -4.646256923675537, -5.840486526489258, -3.3169150352478027, -5.521892070770264, -7.822408676147461, -10.532028198242188, 12.456711769104004, -16.085641860961914], [6.669806480407715, -4.763637542724609, 0.648655891418457, 0.888231098651886, -5.975643157958984, -10.935466766357422, 2.379319667816162, -18.69259262084961, -4.98872184753418, -13.155692100524902], [-2.251880645751953, 14.858161926269531, -4.478455543518066, 0.7152479290962219, -1.9579026699066162, -12.680889129638672, -2.774160861968994, -11.301044464111328, -10.370295524597168, -12.69566822052002], [-1.8843380212783813, -7.50526332
... [484 more characters in messages.jsonl]
~~~~

### Step 42: Astra

Continuing on practice indices 144–151.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[144,145,146,147,148,149,150,151]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[5.050764083862305, -4.495655536651611, -0.1420965939760208, 1.593231201171875, -3.8901588916778564, -8.825689315795898, 2.0205342769622803, -13.431754112243652, -4.7374267578125, -10.594385147094727], [-3.2253732681274414, -9.694252014160156, -5.059136867523193, -5.977030277252197, -5.98186731338501, -1.2316046953201294, -4.377474784851074, 1.8440567255020142, 4.8650431632995605, -9.487772941589355], [-3.3123817443847656, -9.35896110534668, -5.269046306610107, -4.169681072235107, -1.9778085947036743, -2.1066298484802246, -5.855751037597656, -7.825534343719482, 11.105891227722168, -13.955150604248047], [-2.660895824432373, -6.197681427001953, 8.44710922241211, -7.6679182052612305, 2.5609073638916016, -10.816580772399902, -0.18829187750816345, -16.824100494384766, -9.51124095916748, -15.897472381591797], [3.9079203605651855, -5.102230072021484, -0.017574362456798553, -0.6451091170310974, -0.3840178847312927, -8.845683097839355, 5.545070648193359, -12.27753734588623, -2.467562675476074, -10.194777488708496], [-2.8944449424743652, -7.177685737609863, 2.4537835121154785, -4.261693000793457, 3.867673635482788, -11.011566162109375, 5.661561965942383, -16.990774154663086, -6.692780494689941, -13.501282691955566], [5.911750316619873, -4.833423614501953, -0.44943344593048096, 0.3046388626098633, -5.949948787689209, -9.60048770904541, 5.245183944702148, -17.821109771728516, -4.568612098693848, -12.952178955078125], [-1.430638074874878, 16.640615463256836, -5.778552532196045, -0.22574938833713531, -4.232693672180176, -13.151252746582031, -2.4609503746032715, -11.6445894241333, -10.552141189575195, -13.596467018127441]], "shaft_balanced__outputs": [[5.050764083862305, -4.495655536651611, -0.1420965939760208, 1.593231201171875, -3.8901588916778564, -8.825689315795898, 2.0205342769622803, -13.431754112243652, -4.7374267578125, -10.594385147094727], [-3.2253732681274414, -9.694252014160156, -5.059136867523193, -5.977030277252197, -5.98186731338501, -1.2316046953201294, -4.377474784851074, 1.8440567255020142, 4.8650431632995605, -9.487772941589355], [-3.3123817443847656, -9.35896110534668, -5.269046306610107, -4.169681072235107, -1.9778085947036743, -2.1066298484802246, -5.855751037597656, -7.825534343719482, 11.105891227722168, -13.955150604248047], [-2.660895824432373, -6.197681427001953, 8.44710922241211, -7.6679182052612305, 2.5609073638916016, -10.816580772399902, -0.18829187750816345, -16.824100494384766, -9.51124095916748, -15.897472381591797], [3.9079203605651855, -5.102230072021484, -0.017574362456798553, -0.6451091170310974, -0.3840178847312927, -8.845683097839355, 5.545070648193359, -12.27753734588623, -2.467562675476074, -10.194777488708496], [-2.8944449424743652, -7.177685737609863, 2.4537835121154785, -4.261693000793457, 3.867673635482788, -11.011566162109375, 5.661561965942383, -16.990774154663086, -6.692780494689941, -13.501282691955566], [5.911750316619873, -4.833423614501953, -0.
... [476 more characters in messages.jsonl]
~~~~

### Step 43: Astra

Continuing on practice indices 152–159.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[152,153,154,155,156,157,158,159]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.0269267559051514, -13.4573974609375, -7.355343818664551, -9.723663330078125, -5.95505428314209, -3.4679486751556396, -11.348344802856445, -9.760648727416992, 13.101110458374023, -20.878873825073242], [-3.746793746948242, -6.507020473480225, -6.5834527015686035, -7.291520595550537, -8.465895652770996, 8.31594467163086, -5.641653060913086, 3.019249200820923, -3.6505205631256104, -9.76456356048584], [-1.0004956722259521, -7.393596649169922, 2.4678850173950195, -2.356994152069092, 1.9577172994613647, -9.63630199432373, 7.308626174926758, -16.412019729614258, -4.038273811340332, -12.427865982055664], [-0.9394556879997253, 5.045529365539551, -0.24974800646305084, -0.11149199306964874, -1.0741337537765503, -8.042089462280273, 0.20513871312141418, -9.122365951538086, -4.317086696624756, -9.157503128051758], [-1.0917874574661255, -0.5461104512214661, -0.958681583404541, 5.632432460784912, 2.5796854496002197, -4.2703938484191895, -1.3538062572479248, -8.640155792236328, -3.6965062618255615, -7.893894195556641], [-0.9606378674507141, -6.767317771911621, -5.063477993011475, -5.370761394500732, -3.85539174079895, -0.4290634095668793, -1.7613500356674194, -5.172158718109131, 9.728484153747559, -9.33678150177002], [-1.804050087928772, -4.250100135803223, 0.6207776069641113, -3.3692257404327393, 3.947892904281616, -7.677535533905029, 0.25432562828063965, -11.0077486038208, 0.48246148228645325, -10.073502540588379], [0.005282003432512283, -8.62567138671875, -2.1721785068511963, -4.569908618927002, -2.5711307525634766, -3.4310758113861084, -0.032010264694690704, -7.105297088623047, 6.975223541259766, -10.25611686706543]], "shaft_balanced__outputs": [[-2.4965200424194336, -14.164054870605469, -7.839720249176025, -14.213329315185547, -5.622766494750977, -4.4237871170043945, -14.434303283691406, -6.877596855163574, 14.213650703430176, -20.174579620361328], [-4.51946496963501, -12.073126792907715, -2.757337808609009, -39.767696380615234, -29.691362380981445, -0.31473150849342346, -37.19208526611328, 51.578346252441406, 20.236469268798828, -18.985063552856445], [-1.0004956722259521, -7.393596649169922, 2.4678850173950195, -2.356994152069092, 1.9577172994613647, -9.63630199432373, 7.308626174926758, -16.412019729614258, -4.038273811340332, -12.427865982055664], [-0.9394556879997253, 5.045529365539551, -0.24974800646305084, -0.11149199306964874, -1.0741337537765503, -8.042089462280273, 0.20513871312141418, -9.122365951538086, -4.317086696624756, -9.157503128051758], [-1.0917874574661255, -0.5461104512214661, -0.958681583404541, 5.632432460784912, 2.5796854496002197, -4.2703938484191895, -1.3538062572479248, -8.640155792236328, -3.6965062618255615, -7.893894195556641], [-0.9606378674507141, -6.767317771911621, -5.063477993011475, -5.370761394500732, -3.85539174079895, -0.4290634095668793, -1.7613500356674194, -5.172158718109131, 9.728484153747559, -9.33678150177002], [-1.804050087928772, -4.250100135803
... [485 more characters in messages.jsonl]
~~~~

### Step 44: Astra

Continuing on practice indices 160–167.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[160,161,162,163,164,165,166,167]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-1.9269901514053345, -0.7596966624259949, -1.0278958082199097, 3.37099289894104, 3.4987189769744873, -4.672120094299316, -0.9337947368621826, -6.089809417724609, -2.777944564819336, -7.36392068862915], [-0.14441239833831787, -7.54671049118042, 7.391482353210449, -2.8517768383026123, -0.21828733384609222, -8.16964340209961, 0.1449134647846222, -14.455760955810547, -4.620785236358643, -12.643281936645508], [4.561306953430176, -7.910293102264404, 3.9854543209075928, 1.3841755390167236, 1.003543496131897, -10.325113296508789, 4.413022994995117, -18.469036102294922, -1.299527645111084, -13.652485847473145], [1.7918380498886108, -2.0717101097106934, 1.3916500806808472, 0.35195231437683105, -1.7866384983062744, -5.0226922035217285, 1.9909663200378418, -7.2016167640686035, -1.8591525554656982, -6.1956071853637695], [-1.5184309482574463, 12.93553352355957, -4.141222953796387, 0.11370913684368134, -2.6128642559051514, -12.80443000793457, -2.5783824920654297, -10.473978042602539, -9.091106414794922, -12.26832103729248], [-0.9992960691452026, -8.921884536743164, -9.40460205078125, -7.986415863037109, -5.1287641525268555, -0.2897299826145172, -4.138614654541016, -6.853601932525635, 12.958611488342285, -12.893134117126465], [-3.2412946224212646, -7.1388654708862305, -3.6820309162139893, -5.310409069061279, -3.823852300643921, 1.2219163179397583, -4.288183212280273, 0.3582828640937805, 2.1980228424072266, -8.046160697937012], [5.669368743896484, -5.65119743347168, 1.5203970670700073, -0.24892838299274445, -2.79032301902771, -11.74223518371582, 2.299544095993042, -16.665714263916016, -4.336709976196289, -12.56576156616211]], "shaft_balanced__outputs": [[-1.9269901514053345, -0.7596966624259949, -1.0278958082199097, 3.37099289894104, 3.4987189769744873, -4.672120094299316, -0.9337947368621826, -6.089809417724609, -2.777944564819336, -7.36392068862915], [-0.14441239833831787, -7.54671049118042, 7.391482353210449, -2.8517768383026123, -0.21828733384609222, -8.16964340209961, 0.1449134647846222, -14.455760955810547, -4.620785236358643, -12.643281936645508], [4.561306953430176, -7.910293102264404, 3.9854543209075928, 1.3841755390167236, 1.003543496131897, -10.325113296508789, 4.413022994995117, -18.469036102294922, -1.299527645111084, -13.652485847473145], [1.7918380498886108, -2.0717101097106934, 1.3916500806808472, 0.35195231437683105, -1.7866384983062744, -5.0226922035217285, 1.9909663200378418, -7.2016167640686035, -1.8591525554656982, -6.1956071853637695], [-1.5184309482574463, 12.93553352355957, -4.141222953796387, 0.11370913684368134, -2.6128642559051514, -12.80443000793457, -2.5783824920654297, -10.473978042602539, -9.091106414794922, -12.26832103729248], [-0.9992960691452026, -8.921884536743164, -9.40460205078125, -7.986415863037109, -5.1287641525268555, -0.2897299826145172, -4.138614654541016, -6.853601932525635, 12.958611488342285, -12.893134117126465], [-3.2412946224212646, -7.138865470886
... [480 more characters in messages.jsonl]
~~~~

### Step 45: Astra

Continuing on practice indices 168–175.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[168,169,170,171,172,173,174,175]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[1.9998928308486938, -5.261615753173828, -1.1356271505355835, -0.6918351650238037, -2.225471258163452, -3.314591407775879, 1.2647337913513184, -10.572593688964844, -0.5113388299942017, -9.269976615905762], [-3.666719913482666, -6.169136047363281, -5.420032978057861, -6.83627462387085, -7.237301349639893, 6.977138996124268, -4.74321174621582, 2.8838729858398438, -3.0168771743774414, -8.604083061218262], [-5.657035827636719, -7.998493194580078, -5.56821346282959, -8.4964599609375, -8.083861351013184, 1.005794882774353, -6.331525802612305, 7.166224956512451, -1.7878233194351196, -10.35616683959961], [0.06522446870803833, -5.44652795791626, -3.7938501834869385, -4.5232391357421875, -3.539238691329956, -2.915191650390625, 0.7553020715713501, -8.05461597442627, 9.081443786621094, -9.04935073852539], [-5.4032158851623535, -9.645468711853027, -3.4606149196624756, -10.840299606323242, -4.785019874572754, 8.15644359588623, -6.301173686981201, -0.10073342174291611, -3.2455854415893555, -12.203024864196777], [-2.7943527698516846, -8.751818656921387, -4.219621181488037, -9.628181457519531, -5.3671088218688965, 10.8095703125, -3.9133970737457275, 0.6739301681518555, -5.923068523406982, -12.539962768554688], [-2.6045949459075928, -7.890382289886475, -3.2334728240966797, -8.077783584594727, -4.31478214263916, 9.073143005371094, -4.528639316558838, -0.10419120639562607, -3.7549726963043213, -9.320229530334473], [-2.5301175117492676, -5.34581184387207, 6.75714635848999, -3.697732448577881, 1.610617995262146, -9.200495719909668, 0.9662973880767822, -14.357124328613281, -5.827753067016602, -12.486197471618652]], "shaft_balanced__outputs": [[1.7268531322479248, -5.614161491394043, -1.4785076379776, -2.969940423965454, -1.743837833404541, -3.776853084564209, -0.1788654327392578, -9.476717948913574, -0.15665709972381592, -8.722972869873047], [-5.222023010253906, -10.798903465270996, -4.6207594871521, -34.74978256225586, -17.45606803894043, 0.14197906851768494, -28.727096557617188, 35.21207046508789, 12.134947776794434, -11.667634963989258], [-5.657035827636719, -7.998493194580078, -5.56821346282959, -8.4964599609375, -8.083861351013184, 1.005794882774353, -6.331525802612305, 7.166224956512451, -1.7878233194351196, -10.35616683959961], [0.06522446870803833, -5.44652795791626, -3.7938501834869385, -4.5232391357421875, -3.539238691329956, -2.915191650390625, 0.7553020715713501, -8.05461597442627, 9.081443786621094, -9.04935073852539], [-5.4032158851623535, -9.645468711853027, -3.4606149196624756, -10.840299606323242, -4.785019874572754, 8.15644359588623, -6.301173686981201, -0.10073342174291611, -3.2455854415893555, -12.203024864196777], [-3.444831609725952, -12.409172058105469, -2.0784170627593994, -31.108383178710938, -18.150503158569336, 5.192322731018066, -24.29100227355957, 31.31964111328125, 9.034564971923828, -17.877960205078125], [-3.585181713104248, -11.174452781677246, -2.3462297916412354, -27.756
... [446 more characters in messages.jsonl]
~~~~

### Step 46: Astra

Continuing on practice indices 176–183.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[176,177,178,179,180,181,182,183]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[5.520801544189453, -2.9029059410095215, -1.4538767337799072, 1.912590742111206, -3.740182399749756, -6.851406574249268, 5.410219669342041, -15.097557067871094, -5.435312271118164, -10.877487182617188], [-5.487243175506592, -10.77413558959961, -4.64807653427124, -11.652595520019531, -2.4945693016052246, 9.167791366577148, -6.901268005371094, -3.7135229110717773, -6.637774467468262, -15.287344932556152], [-3.3484749794006348, -7.91632080078125, -3.276555299758911, -10.085637092590332, -3.3209030628204346, 7.466137409210205, -4.924675941467285, -0.6998053789138794, -5.634843826293945, -11.404346466064453], [-3.4690396785736084, -1.938768744468689, 0.7044503688812256, 3.417665719985962, 4.6624932289123535, -5.123201847076416, -0.29693716764450073, -8.136215209960938, -1.970125436782837, -8.276113510131836], [-3.175586223602295, -6.939648628234863, -3.7801835536956787, -8.246170043945312, -6.181242942810059, 5.828649044036865, -2.011963367462158, 1.0495643615722656, -2.890313148498535, -9.158869743347168], [-1.8516567945480347, 14.975936889648438, -5.6696577072143555, 0.4195600152015686, -4.134400844573975, -13.291528701782227, -3.141083002090454, -10.682588577270508, -10.501679420471191, -13.593875885009766], [0.16384100914001465, -0.3925451338291168, -2.6696250438690186, 7.6838459968566895, -2.099330186843872, -6.837640762329102, -0.879615306854248, -12.846099853515625, -6.134294509887695, -11.531907081604004], [-1.142972707748413, 13.227569580078125, -5.220799922943115, 0.655177891254425, -3.6740634441375732, -12.7216215133667, -2.1989638805389404, -10.848978042602539, -9.657236099243164, -12.829093933105469]], "shaft_balanced__outputs": [[5.520801544189453, -2.9029059410095215, -1.4538767337799072, 1.912590742111206, -3.740182399749756, -6.851406574249268, 5.410219669342041, -15.097557067871094, -5.435312271118164, -10.877487182617188], [-5.487243175506592, -10.77413558959961, -4.64807653427124, -11.652595520019531, -2.4945693016052246, 9.167791366577148, -6.901268005371094, -3.7135229110717773, -6.637774467468262, -15.287344932556152], [-3.3484749794006348, -7.91632080078125, -3.276555299758911, -10.085637092590332, -3.3209030628204346, 7.466137409210205, -4.924675941467285, -0.6998053789138794, -5.634843826293945, -11.404346466064453], [-3.4690396785736084, -1.938768744468689, 0.7044503688812256, 3.417665719985962, 4.6624932289123535, -5.123201847076416, -0.29693716764450073, -8.136215209960938, -1.970125436782837, -8.276113510131836], [-3.725963592529297, -10.386271476745605, -1.59882390499115, -28.426912307739258, -18.73831558227539, 0.511480450630188, -21.370445251464844, 30.482707977294922, 11.529134750366211, -14.505338668823242], [-1.8516567945480347, 14.975936889648438, -5.6696577072143555, 0.4195600152015686, -4.134400844573975, -13.291528701782227, -3.141083002090454, -10.682588577270508, -10.501679420471191, -13.593875885009766], [0.16384100914001465, -0.392545133829116
... [480 more characters in messages.jsonl]
~~~~

### Step 47: Astra

Continuing on practice indices 184–191.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[184,185,186,187,188,189,190,191]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.4902191162109375, -7.464932441711426, 5.560618877410889, -7.67606258392334, 7.784613132476807, -12.10633373260498, 0.052760861814022064, -21.203725814819336, -6.929479598999023, -17.361909866333008], [-5.979012966156006, -5.856339931488037, -6.50369119644165, -8.239839553833008, -8.114696502685547, 2.7787795066833496, -6.672338962554932, 7.498890399932861, -1.718650460243225, -10.330378532409668], [-3.951136589050293, -7.587002754211426, 3.9052741527557373, -7.930545806884766, 7.288248062133789, -11.933274269104004, 2.1656713485717773, -18.820018768310547, -10.970405578613281, -16.190597534179688], [-5.686896800994873, -13.272619247436523, -5.574548244476318, -14.905062675476074, -6.26468563079834, 13.34390640258789, -5.497339248657227, -4.08254337310791, -10.069618225097656, -17.65450096130371], [-4.349777698516846, -9.123932838439941, -2.793553352355957, -10.156763076782227, -3.8651692867279053, 7.0002617835998535, -4.548994064331055, -0.8304398059844971, -8.19725227355957, -12.0999755859375], [2.0925917625427246, -0.24963971972465515, -0.44545453786849976, 1.022139310836792, -1.8678094148635864, -6.886559963226318, 2.350788116455078, -10.74109172821045, -3.903909206390381, -8.298993110656738], [-1.00653874874115, -5.55118465423584, -4.3957414627075195, -6.5894575119018555, -3.6601359844207764, -1.78447687625885, -0.18526700139045715, -8.153326034545898, 10.895730972290039, -10.026779174804688], [-3.3803789615631104, -6.424073219299316, -8.401823997497559, -9.35440444946289, -10.744338035583496, 13.100921630859375, -6.987441062927246, 3.509983539581299, -9.516286849975586, -12.481826782226562]], "shaft_balanced__outputs": [[-2.4902191162109375, -7.464932441711426, 5.560618877410889, -7.67606258392334, 7.784613132476807, -12.10633373260498, 0.052760861814022064, -21.203725814819336, -6.929479598999023, -17.361909866333008], [-5.979012966156006, -5.856339931488037, -6.50369119644165, -8.239839553833008, -8.114696502685547, 2.7787795066833496, -6.672338962554932, 7.498890399932861, -1.718650460243225, -10.330378532409668], [-3.951136589050293, -7.587002754211426, 3.9052741527557373, -7.930545806884766, 7.288248062133789, -11.933274269104004, 2.1656713485717773, -18.820018768310547, -10.970405578613281, -16.190597534179688], [-6.0901198387146, -14.738577842712402, -5.088412284851074, -23.655466079711914, -10.22751522064209, 11.146032333374023, -13.312458992004395, 6.942187786102295, -4.810718059539795, -19.074947357177734], [-4.349777698516846, -9.123932838439941, -2.793553352355957, -10.156763076782227, -3.8651692867279053, 7.0002617835998535, -4.548994064331055, -0.8304398059844971, -8.19725227355957, -12.0999755859375], [2.0925917625427246, -0.24963971972465515, -0.44545453786849976, 1.022139310836792, -1.8678094148635864, -6.886559963226318, 2.350788116455078, -10.74109172821045, -3.903909206390381, -8.298993110656738], [-1.00653874874115, -5.55118465423584, -4.39574146270751
... [459 more characters in messages.jsonl]
~~~~

### Step 48: Astra

This completes the source/balanced-spatial comparison on all 200 practice inputs.

```execute
{"networks":["source","/work/shaft_balanced.npz"],"inputs":{"set":"practice","index":[192,193,194,195,196,197,198,199]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-4.816132068634033, -5.073681831359863, -5.166254997253418, -6.257669448852539, -5.81564998626709, 4.026054382324219, -4.793726444244385, 6.077582359313965, -2.759317636489868, -7.717272758483887], [0.6912369728088379, 2.227968692779541, -1.647679090499878, 4.795893669128418, -1.9909552335739136, -7.038787364959717, -1.7273612022399902, -13.132307052612305, -7.056699275970459, -10.480216979980469], [-1.6261565685272217, -5.356724262237549, 5.885661602020264, -3.1890156269073486, 1.1214326620101929, -8.073541641235352, 0.3074842095375061, -12.481452941894531, -4.873972415924072, -11.551214218139648], [-1.511020302772522, -1.3397964239120483, 3.017406702041626, 1.843250036239624, 3.636733293533325, -9.341400146484375, -0.7482531070709229, -13.120343208312988, -2.4650719165802, -10.05684757232666], [-3.0734729766845703, -3.0682716369628906, 0.11881379783153534, 3.4944636821746826, 4.061683654785156, -5.19715690612793, 1.4615111351013184, -8.390350341796875, -1.6763124465942383, -8.158464431762695], [-4.491047382354736, -3.2647171020507812, 2.3230361938476562, -3.699390172958374, 4.127930164337158, -7.9403252601623535, 0.17559894919395447, -10.961475372314453, -5.096229553222656, -11.398755073547363], [-1.997138261795044, -5.263375759124756, -3.6692497730255127, -4.428629398345947, -5.989817142486572, 7.667561054229736, -3.299567222595215, 0.273457795381546, -2.8318216800689697, -7.3507561683654785], [-3.6772780418395996, -6.627815246582031, -5.997073650360107, -8.880507469177246, -7.672914505004883, 10.378400802612305, -5.242136001586914, 1.9569475650787354, -4.996901035308838, -10.111661911010742]], "shaft_balanced__outputs": [[-6.13554573059082, -10.411754608154297, -3.0073230266571045, -37.97408676147461, -21.458660125732422, -4.033236980438232, -33.61982727050781, 47.537601470947266, 17.15959930419922, -13.640909194946289], [0.6912369728088379, 2.227968692779541, -1.647679090499878, 4.795893669128418, -1.9909552335739136, -7.038787364959717, -1.7273612022399902, -13.132307052612305, -7.056699275970459, -10.480216979980469], [-1.6261565685272217, -5.356724262237549, 5.885661602020264, -3.1890156269073486, 1.1214326620101929, -8.073541641235352, 0.3074842095375061, -12.481452941894531, -4.873972415924072, -11.551214218139648], [-1.511020302772522, -1.3397964239120483, 3.017406702041626, 1.843250036239624, 3.636733293533325, -9.341400146484375, -0.7482531070709229, -13.120343208312988, -2.4650719165802, -10.05684757232666], [-3.0734729766845703, -3.0682716369628906, 0.11881379783153534, 3.4944636821746826, 4.061683654785156, -5.19715690612793, 1.4615111351013184, -8.390350341796875, -1.6763124465942383, -8.158464431762695], [-4.491047382354736, -3.2647171020507812, 2.3230361938476562, -3.699390172958374, 4.127930164337158, -7.9403252601623535, 0.17559894919395447, -10.961475372314453, -5.096229553222656, -11.398755073547363], [-1.8374056816101074, -6.668257713317871, -1.777129769325
... [459 more characters in messages.jsonl]
~~~~

### Step 49: Astra

I’ll use the remaining passes to complete the unbalanced spatial candidate’s comparison, starting with indices 32–47.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[1.3266804218292236, -14.509204864501953, -3.945460319519043, -30.902189254760742, -2.9117259979248047, -9.718305587768555, -16.34535026550293, 5.149852752685547, 15.711226463317871, -9.77739429473877], [-1.5010792016983032, -2.9373550415039062, 1.2117085456848145, 2.4899752140045166, 3.6546614170074463, -5.585324764251709, 0.822659969329834, -9.817583084106445, -2.270437002182007, -7.894679546356201], [1.6902579069137573, -3.7520604133605957, 3.448408842086792, 0.31692177057266235, 1.3870205879211426, -7.006505966186523, 3.556025981903076, -11.158236503601074, -0.16216209530830383, -9.453588485717773], [-2.750722885131836, -11.203046798706055, -1.7186051607131958, -48.85126876831055, -31.164710998535156, -3.3321409225463867, -45.69612121582031, 60.679080963134766, 24.35454559326172, -18.250499725341797], [3.8508801460266113, -5.748000621795654, -0.5051432251930237, 0.4999327063560486, 0.9836422801017761, -9.11154556274414, 6.171178340911865, -13.999164581298828, -2.7222402095794678, -10.825234413146973], [-0.8228762149810791, -8.361616134643555, 0.10658042132854462, -3.423597812652588, 4.905514717102051, -13.809560775756836, 7.932394981384277, -19.640701293945312, -5.474763870239258, -15.882905006408691], [-0.23392879962921143, -6.1789093017578125, 0.6520334482192993, 2.7761728763580322, 3.0538690090179443, -7.38351583480835, 1.6673320531845093, -14.467864036560059, -2.6479945182800293, -11.177292823791504], [-1.686571717262268, -3.8960108757019043, 5.024016857147217, -2.8390820026397705, 1.9148036241531372, -9.581368446350098, 3.4615488052368164, -14.768074989318848, -6.484891891479492, -13.170085906982422], [-1.3153389692306519, -5.500348091125488, 2.8567559719085693, -3.061159133911133, -0.07651470601558685, -4.907433986663818, 1.1415235996246338, -11.827669143676758, -6.408096790313721, -11.924347877502441], [0.15984869003295898, -4.74397087097168, 6.39557409286499, -3.2394344806671143, 0.5474820137023926, -11.193031311035156, 1.72406005859375, -15.267562866210938, -5.431521415710449, -12.82565689086914], [-7.217203140258789, -7.895398139953613, -5.53265905380249, -9.318364143371582, -8.094091415405273, 2.471588134765625, -7.542359352111816, 8.47667121887207, -3.9907422065734863, -11.139348030090332], [-8.280362129211426, -9.317277908325195, -6.981612205505371, -26.897136688232422, -11.599987983703613, -1.273807168006897, -22.694957733154297, 26.94162940979004, 7.891027450561523, -10.729137420654297], [-3.965365409851074, -6.457571983337402, 2.899134397506714, -6.446112632751465, 5.972349643707275, -10.270822525024414, 2.706270694732666, -15.4447603225708, -8.595268249511719, -13.758440017700195], [-5.183091163635254, -5.0531697273254395, 3.6842286586761475, -5.611179351806641, 6.040738582611084, -11.576321601867676, 1.1334590911865234, -15.773336410522461, -6.413362503051758, -15.02644157409668], [-3.0215346813201904, 8.712970733642578, -4.0252275466918945, -2.185371637
... [445 more characters in messages.jsonl]
~~~~

### Step 50: Astra

Continuing the unchanged unbalanced-spatial comparison on indices 48–63.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-4.307030200958252, -6.481175899505615, 5.186654567718506, -8.396162033081055, 5.2232537269592285, -9.870601654052734, 1.0466607809066772, -16.0721378326416, -6.805635929107666, -14.67554759979248], [-3.5349228382110596, -10.14553451538086, -7.446317672729492, -19.39141845703125, -1.3017094135284424, -6.049955368041992, -15.09156322479248, 2.272343397140503, 14.556665420532227, -11.212617874145508], [-1.6616486310958862, 11.34567642211914, -3.9437904357910156, 1.499305009841919, -1.0758626461029053, -8.823987007141113, -2.3886425495147705, -9.15260124206543, -8.770452499389648, -10.283123970031738], [-1.5832476615905762, 13.260501861572266, -4.877530574798584, 0.10550050437450409, -3.249474048614502, -10.346353530883789, -2.131303071975708, -9.254560470581055, -8.337042808532715, -11.240175247192383], [-1.4319530725479126, -9.058647155761719, -7.1972479820251465, -7.1357421875, -4.949132919311523, -1.1149226427078247, -2.2306177616119385, -7.476611614227295, 13.532198905944824, -12.363377571105957], [-7.159328460693359, -8.856645584106445, -5.4033684730529785, -19.14302635192871, -5.895015716552734, 0.652866542339325, -13.438057899475098, 13.550052642822266, -0.8290878534317017, -7.886307239532471], [-2.599172353744507, -7.339162826538086, -4.102850437164307, -7.026967525482178, -2.0555918216705322, 4.427555561065674, -2.5335865020751953, -3.7862417697906494, 0.8822577595710754, -10.440559387207031], [1.119378685951233, -2.651139736175537, 0.39968341588974, 4.879476547241211, 0.5054847002029419, -3.961977243423462, 1.4389780759811401, -11.915376663208008, -3.2548904418945312, -9.036691665649414], [-8.022324562072754, -8.064091682434082, -5.884000301361084, -18.072874069213867, -6.077077865600586, 1.6380138397216797, -13.371480941772461, 13.343990325927734, -2.227670431137085, -8.4656982421875], [-2.68392276763916, -13.977161407470703, -9.041862487792969, -30.18614387512207, -0.8642736077308655, -8.366029739379883, -22.98531723022461, 4.275270462036133, 19.49526596069336, -12.764150619506836], [-4.23022985458374, -19.90184211730957, -2.8687422275543213, -84.38211822509766, -47.70860290527344, -6.042746543884277, -73.69561004638672, 98.86913299560547, 37.735172271728516, -27.21169662475586], [-4.792869567871094, -16.274385452270508, -3.378871202468872, -61.671836853027344, -36.24464797973633, -3.053361177444458, -53.38560104370117, 72.14102172851562, 28.75827407836914, -22.098705291748047], [-2.7459044456481934, -3.6254820823669434, 5.903069019317627, -3.3676869869232178, 4.267806053161621, -12.855121612548828, 0.7443252205848694, -16.336605072021484, -4.609757423400879, -13.924858093261719], [-2.500498056411743, -8.834689140319824, 2.998272657394409, -4.89634370803833, 3.4702703952789307, -10.289663314819336, 5.731274604797363, -17.277347564697266, -6.93538236618042, -14.348297119140625], [-0.042454835027456284, -2.0702576637268066, -0.6512019038200378, 7.028583526611328, 0.6
... [430 more characters in messages.jsonl]
~~~~

### Step 51: Astra

Continuing on practice indices 64–79.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-7.756475448608398, -7.3083977699279785, -7.140585422515869, -14.419273376464844, -4.818382263183594, 0.5884378552436829, -11.087431907653809, 10.079086303710938, 0.9302170276641846, -7.5652241706848145], [-6.93646240234375, -6.461264610290527, -4.168970108032227, -6.794445037841797, -6.759269714355469, 1.6502782106399536, -6.529562473297119, 7.162524700164795, -2.759525775909424, -9.986274719238281], [-2.0848917961120605, -7.9929351806640625, -1.4351660013198853, -31.451553344726562, -7.212063789367676, -2.3221323490142822, -20.662006378173828, 24.3291072845459, 7.355038166046143, -5.378095626831055], [-5.850775241851807, -14.542552947998047, -4.122104644775391, -51.51035690307617, -31.339927673339844, 3.918156147003174, -44.81961441040039, 56.69483184814453, 18.500526428222656, -21.19554901123047], [-2.001359224319458, -3.3861966133117676, 5.980828762054443, -4.15468692779541, 1.9000650644302368, -9.83634090423584, 1.0280154943466187, -13.549225807189941, -7.462272644042969, -12.523159980773926], [5.61295223236084, -10.3663911819458, -0.7323348522186279, -17.258909225463867, -1.8544505834579468, -18.279193878173828, -6.435749053955078, -15.038468360900879, -2.813671827316284, -13.0319242477417], [0.8707032203674316, -1.7277642488479614, 0.04816223680973053, 1.6095529794692993, 0.7796614766120911, -4.926540851593018, 2.737231731414795, -7.973571300506592, -1.6082144975662231, -6.4029412269592285], [-1.1034215688705444, -3.241197109222412, 0.6273921728134155, 5.733199119567871, 2.323646306991577, -4.991805076599121, 0.601270318031311, -11.97292709350586, -2.196331739425659, -9.708497047424316], [-2.877443313598633, -8.055784225463867, 4.9820356369018555, -4.146365642547607, 6.670808792114258, -11.668577194213867, 0.1857486069202423, -19.43630027770996, -1.1094200611114502, -15.138662338256836], [-6.134026527404785, -11.743478775024414, -5.1762471199035645, -38.659366607666016, -14.769429206848145, 1.4080477952957153, -30.75010871887207, 35.106346130371094, 11.37022876739502, -10.675454139709473], [4.261109828948975, -6.142778396606445, 1.151581048965454, -1.4051599502563477, 0.21128951013088226, -10.645501136779785, 6.595568656921387, -15.257225036621094, -3.1301331520080566, -12.200082778930664], [-0.4252176582813263, -4.480769157409668, -2.108687400817871, -4.094967842102051, -2.0750679969787598, -2.250945806503296, 0.643268346786499, -6.208529949188232, 7.705191135406494, -7.729491233825684], [-7.133854866027832, -10.28660774230957, -7.116322040557861, -19.545263290405273, -5.824666976928711, -0.22841259837150574, -13.233198165893555, 12.312149047851562, -1.6302107572555542, -8.531676292419434], [0.36247098445892334, -6.903987884521484, -2.6975200176239014, -7.931074142456055, -5.162352561950684, -0.030868422240018845, 1.721238136291504, -6.217609882354736, 7.721581935882568, -9.30069637298584], [0.18422138690948486, -1.3348649740219116, -1.6987090110778809, 5.11112976074
... [442 more characters in messages.jsonl]
~~~~

### Step 52: Astra

Continuing on practice indices 80–95.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-5.041831970214844, -7.501956939697266, 3.9971935749053955, -8.995965957641602, 7.425766944885254, -13.108569145202637, 1.8181796073913574, -19.2232608795166, -9.638792991638184, -17.273818969726562], [-7.7710394859313965, -14.928659439086914, -4.209408760070801, -25.937580108642578, -8.854975700378418, 6.876107692718506, -14.457901954650879, 10.089167594909668, -1.1380901336669922, -16.952669143676758], [-3.6365485191345215, -5.626160621643066, 2.1314780712127686, -2.6515753269195557, 3.12106990814209, -7.137223720550537, 2.6077706813812256, -10.846696853637695, -3.1599631309509277, -9.590937614440918], [-4.655546188354492, -7.085594654083252, -2.637481451034546, -7.781581878662109, -2.573848009109497, 6.935274600982666, -4.516931533813477, -3.2157955169677734, -8.389120101928711, -13.39820671081543], [-1.5959804058074951, -7.393514633178711, -1.6367852687835693, -22.64283561706543, 2.2904834747314453, -11.866889953613281, -12.279001235961914, 1.6381478309631348, 3.3940346240997314, -3.8481905460357666], [3.785161018371582, -5.719587802886963, -1.6966552734375, -7.827022075653076, -0.20039324462413788, -10.984130859375, -3.0737547874450684, -8.219042778015137, -1.0348544120788574, -7.925169944763184], [-1.1476291418075562, -0.28412139415740967, -2.4242916107177734, 5.84921932220459, -1.2609810829162598, -3.7676069736480713, -1.9508435726165771, -8.742888450622559, -2.5848429203033447, -9.234319686889648], [-1.0915125608444214, 11.566567420959473, -4.159811496734619, 1.4224015474319458, -2.084261178970337, -9.170339584350586, -1.6864218711853027, -10.146812438964844, -8.614802360534668, -10.662595748901367], [-3.8913323879241943, -8.865217208862305, -2.4966249465942383, -30.006752014160156, -16.168970108032227, -0.12586703896522522, -25.01861572265625, 33.06357955932617, 12.560017585754395, -10.22679615020752], [1.3157422542572021, -1.9826544523239136, -1.3986907005310059, 5.872420310974121, -2.114020586013794, -4.825148582458496, 1.3735162019729614, -11.304763793945312, -4.385974884033203, -9.786940574645996], [-2.8361339569091797, -8.1622896194458, -4.116469860076904, -10.018768310546875, -4.667235374450684, 9.948387145996094, -7.629218578338623, -5.085251808166504, -9.422616958618164, -15.783087730407715], [-2.0240678787231445, -23.8740291595459, -2.2102560997009277, -91.79854583740234, -48.67460632324219, -6.759699821472168, -76.06127166748047, 100.97923278808594, 39.692108154296875, -29.098909378051758], [-4.097415447235107, -6.111400604248047, 6.063803195953369, -4.938170433044434, 4.027080535888672, -10.425786018371582, 1.453787088394165, -15.49251937866211, -6.290073394775391, -13.926885604858398], [-6.482229709625244, -13.356969833374023, -2.2006430625915527, -61.5628547668457, -39.396270751953125, -0.3937288820743561, -58.13481903076172, 77.28274536132812, 22.66341781616211, -23.75179100036621], [-5.331047534942627, -14.016363143920898, -1.1152626276016235, -46.693
... [441 more characters in messages.jsonl]
~~~~

### Step 53: Astra

Continuing on practice indices 96–111.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-2.1924967765808105, -8.096363067626953, 3.715053081512451, -5.183222770690918, 2.8256547451019287, -7.30559778213501, 3.1378254890441895, -13.905964851379395, -5.721532821655273, -11.534062385559082], [-1.3539117574691772, -7.777717590332031, -3.9354445934295654, -4.561949729919434, -4.417523384094238, -0.32950857281684875, -0.7175207138061523, -5.001025199890137, 8.03683853149414, -8.697447776794434], [1.315084457397461, 0.3714240789413452, -0.7113669514656067, -1.5519802570343018, -2.1525931358337402, -4.6284003257751465, 2.187199115753174, -6.9951629638671875, -0.44159889221191406, -5.001049518585205], [-7.825087547302246, -11.345693588256836, -8.575334548950195, -35.00395202636719, -12.047422409057617, 2.1812541484832764, -27.396371841430664, 26.97637367248535, 9.544973373413086, -9.331323623657227], [-1.968488335609436, 9.924991607666016, -2.175286293029785, 0.5623133182525635, 0.1111331433057785, -12.902225494384766, -1.4779847860336304, -10.710962295532227, -8.14019775390625, -11.870803833007812], [0.12747609615325928, -4.377017974853516, -0.7622978687286377, 3.207643985748291, 0.6661140322685242, -8.589866638183594, -1.5723328590393066, -11.722640991210938, -2.2091405391693115, -9.077630996704102], [-4.3462982177734375, -10.396477699279785, -0.5473593473434448, -46.74630355834961, -32.952369689941406, -2.431194543838501, -45.50961685180664, 62.989463806152344, 23.43527603149414, -18.46632957458496], [-1.1302134990692139, -4.816551685333252, 0.47046321630477905, -1.7167112827301025, -0.2558324635028839, -2.1676416397094727, 0.4919537901878357, -4.974178314208984, 3.2404959201812744, -6.290350914001465], [-3.4588699340820312, -8.112656593322754, -1.504440426826477, -23.681169509887695, -15.516324043273926, 4.439469814300537, -21.05853843688965, 21.00868797302246, 4.0013017654418945, -12.49198055267334], [2.2032599449157715, -3.8117008209228516, -0.6548688411712646, 1.1746575832366943, -1.474648118019104, -5.736430644989014, 0.4166749119758606, -10.74348258972168, 0.49342069029808044, -10.392595291137695], [-3.87609601020813, -4.43991756439209, 2.468258857727051, -3.746159553527832, 7.2523980140686035, -10.841085433959961, 0.16178971529006958, -15.169037818908691, -2.220597267150879, -13.680464744567871], [7.335458278656006, -5.245089530944824, -2.6887009143829346, -4.205513000488281, -5.445580959320068, -13.777652740478516, 0.9897071123123169, -17.041101455688477, -2.886335849761963, -13.448963165283203], [-1.431026816368103, -5.4850969314575195, 4.359756946563721, -5.436379909515381, 2.6218059062957764, -9.806715965270996, 3.4172019958496094, -15.913410186767578, -7.3914408683776855, -13.53004264831543], [4.287639617919922, -6.631157875061035, -0.4311433434486389, -8.316798210144043, -1.9880915880203247, -11.097437858581543, -2.642129898071289, -9.404333114624023, -1.0811525583267212, -9.211516380310059], [-0.9329407215118408, 8.69285774230957, -4.2255964279174805, 1
... [458 more characters in messages.jsonl]
~~~~

### Step 54: Astra

Continuing on practice indices 112–127.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[7.553906440734863, -4.980395793914795, 1.3229821920394897, -1.695333480834961, -1.890060305595398, -14.526012420654297, 1.8900094032287598, -19.497983932495117, -5.462427139282227, -14.589804649353027], [-6.845287799835205, -7.248603343963623, -6.859622478485107, -12.844242095947266, -7.039966583251953, 1.1927512884140015, -9.857640266418457, 11.136407852172852, -0.4264322519302368, -9.43838119506836], [4.027489185333252, -2.2194032669067383, -0.11857625842094421, 0.6144419312477112, -2.564338207244873, -4.833584308624268, 2.6061034202575684, -10.927262306213379, -3.3358378410339355, -8.1340913772583], [-1.739233374595642, -9.296039581298828, -3.6773345470428467, -27.578163146972656, -17.568906784057617, 2.2800064086914062, -24.79579734802246, 27.817312240600586, 8.898002624511719, -12.97027587890625], [4.27738094329834, -3.742854118347168, 0.5792368054389954, 0.21591781079769135, -1.4214839935302734, -6.632395267486572, 4.377096652984619, -13.699834823608398, -4.927221775054932, -10.485391616821289], [0.8473834991455078, -6.671405792236328, -1.1659880876541138, -7.536081314086914, 0.37587860226631165, -6.158280849456787, -4.287107467651367, -6.032318115234375, 1.656193494796753, -6.108325481414795], [-1.2255347967147827, -3.200577735900879, -2.265752077102661, -9.456602096557617, -1.0129355192184448, -4.636064052581787, -4.150961399078369, -5.536803722381592, 7.987590312957764, -7.26774263381958], [-0.9785082340240479, -1.1401143074035645, -0.762798011302948, 9.012198448181152, 1.5132850408554077, -6.442119121551514, -0.2778024673461914, -13.680726051330566, -6.265980243682861, -12.392250061035156], [-3.794935464859009, -8.348160743713379, 2.8213255405426025, -5.4288177490234375, 4.1541008949279785, -12.241327285766602, 7.679973602294922, -19.6038761138916, -7.97950553894043, -15.47999382019043], [-5.409886837005615, -13.264305114746094, -2.736419916152954, -33.76894760131836, -9.263775825500488, 3.808311700820923, -21.17542839050293, 21.530607223510742, 3.143939256668091, -12.757396697998047], [-5.222493648529053, -4.337833404541016, 5.897532939910889, -7.132343292236328, 6.8318986892700195, -15.587804794311523, 1.8683722019195557, -21.096233367919922, -9.562582969665527, -18.734899520874023], [-3.0638139247894287, -5.839289665222168, 3.7511484622955322, -2.041691541671753, 6.234688758850098, -11.412799835205078, 1.6336615085601807, -16.41695785522461, -4.194820404052734, -12.904143333435059], [-3.1363329887390137, -7.92999267578125, 1.3158997297286987, -4.350379467010498, 5.0272345542907715, -11.626348495483398, 7.019237518310547, -18.199499130249023, -6.477533340454102, -14.703641891479492], [3.051429510116577, -1.4280834197998047, -1.2565547227859497, 0.30378007888793945, -3.9767186641693115, -8.066201210021973, 1.993889570236206, -11.420534133911133, -2.8223984241485596, -8.480329513549805], [-5.457315444946289, -4.390929222106934, -2.4885807037353516, -15.344647407531
... [442 more characters in messages.jsonl]
~~~~

### Step 55: Astra

Continuing on practice indices 128–143.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-3.9040732383728027, -10.381478309631348, -3.576033353805542, -11.878523826599121, -3.2701733112335205, 7.796284198760986, -5.5126190185546875, -2.276947021484375, -6.037958145141602, -13.738846778869629], [-3.920088529586792, -10.346414566040039, -3.962754487991333, -33.485233306884766, -24.996408462524414, 4.030486106872559, -29.749469757080078, 37.55562210083008, 13.256360054016113, -16.90475845336914], [-2.795985221862793, -11.236015319824219, -8.11427116394043, -8.243151664733887, -6.8006157875061035, -0.8172587752342224, -3.1329028606414795, -6.885332107543945, 14.673097610473633, -13.71231460571289], [2.318265914916992, -8.69488525390625, -1.4426480531692505, -16.96274757385254, -0.03512532636523247, -13.906853675842285, -7.608549118041992, -6.980442523956299, -0.20709475874900818, -7.610565185546875], [-5.50091028213501, -13.914188385009766, -3.4175148010253906, -54.37559127807617, -32.91722106933594, -2.992046594619751, -48.216407775878906, 65.92718505859375, 24.513805389404297, -19.216527938842773], [-2.455604076385498, 18.510892868041992, -6.137486934661865, -0.497378945350647, -2.970540761947632, -15.577165603637695, -3.2604708671569824, -12.052555084228516, -12.297152519226074, -15.282194137573242], [-4.688566207885742, -11.735780715942383, -1.4661144018173218, -60.640602111816406, -39.18255615234375, -2.1612799167633057, -58.23380661010742, 78.50975799560547, 23.89718246459961, -22.93115234375], [-6.318078994750977, -6.603489875793457, -3.7928993701934814, -8.222267150878906, -7.354104042053223, 2.4860899448394775, -5.818353652954102, 6.934452533721924, -4.745344161987305, -10.37209415435791], [-0.9701498746871948, -2.922330856323242, 4.997241497039795, -1.0890381336212158, 3.370651960372925, -7.977968692779541, -1.0134304761886597, -13.371225357055664, -3.0185298919677734, -9.53455638885498], [-1.4414697885513306, 17.200956344604492, -6.644848346710205, -0.30423271656036377, -3.228278398513794, -14.187944412231445, -2.4769036769866943, -11.670724868774414, -11.411507606506348, -14.103585243225098], [0.9269134998321533, -0.5972818732261658, 4.636804103851318, -0.23565547168254852, -2.1765153408050537, -11.038064956665039, 0.35633474588394165, -13.123885154724121, -3.595677614212036, -10.930164337158203], [-1.8526561260223389, -12.539327621459961, -5.414477825164795, -15.807119369506836, -3.569091558456421, -7.715671062469482, -15.059507369995117, -2.9713854789733887, 15.589959144592285, -15.121828079223633], [6.669806480407715, -4.763637542724609, 0.648655891418457, 0.888231098651886, -5.975643157958984, -10.935466766357422, 2.379319667816162, -18.69259262084961, -4.98872184753418, -13.155692100524902], [-2.251880645751953, 14.858161926269531, -4.478455543518066, 0.7152479290962219, -1.9579026699066162, -12.680889129638672, -2.774160861968994, -11.301044464111328, -10.370295524597168, -12.69566822052002], [-1.8843380212783813, -7.505263328552246, 6.298031330108
... [456 more characters in messages.jsonl]
~~~~

### Step 56: Astra

Continuing on practice indices 144–159.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[4.496652603149414, -5.211117744445801, -0.837943971157074, -3.029994010925293, -2.9127237796783447, -9.763812065124512, -0.9091308116912842, -11.207764625549316, -4.017628192901611, -9.484282493591309], [-3.6228039264678955, -10.595294952392578, -5.150984764099121, -11.503026008605957, -7.1986894607543945, -2.5261855125427246, -8.810689926147461, 7.298807621002197, 7.324223041534424, -9.605863571166992], [-4.338008403778076, -10.683235168457031, -6.557016849517822, -12.726983070373535, -0.1686365157365799, -3.843036413192749, -11.278380393981934, -3.7090682983398438, 12.43819522857666, -11.900418281555176], [-2.660895824432373, -6.197681427001953, 8.44710922241211, -7.6679182052612305, 2.5609073638916016, -10.816580772399902, -0.18829187750816345, -16.824100494384766, -9.51124095916748, -15.897472381591797], [3.8068325519561768, -5.232753276824951, -0.14451943337917328, -1.4885342121124268, -0.20570237934589386, -9.016826629638672, 5.010605335235596, -11.871809959411621, -2.3362483978271484, -9.99225902557373], [-2.8944449424743652, -7.177685737609863, 2.4537835121154785, -4.261693000793457, 3.867673635482788, -11.011566162109375, 5.661561965942383, -16.990774154663086, -6.692780494689941, -13.501282691955566], [5.030463218688965, -5.9713311195373535, -1.556145191192627, -7.048373699188232, -4.395386219024658, -11.09252643585205, 0.5856945514678955, -14.283964157104492, -3.423807144165039, -11.186614990234375], [-1.430638074874878, 16.640615463256836, -5.778552532196045, -0.22574938833713531, -4.232693672180176, -13.151252746582031, -2.4609503746032715, -11.6445894241333, -10.552141189575195, -13.596467018127441], [-3.877995014190674, -16.71729850769043, -8.766660690307617, -30.123992919921875, -6.990640640258789, -7.996046543121338, -26.364540100097656, 6.323949813842773, 19.862621307373047, -19.220766067504883], [-5.559634208679199, -13.99746322631836, -3.453287363052368, -51.75827407836914, -30.730642318725586, -3.007464647293091, -46.18622589111328, 61.53715896606445, 24.499286651611328, -18.271352767944336], [-1.0004956722259521, -7.393596649169922, 2.4678850173950195, -2.356994152069092, 1.9577172994613647, -9.63630199432373, 7.308626174926758, -16.412019729614258, -4.038273811340332, -12.427865982055664], [-0.9394556879997253, 5.045529365539551, -0.24974800646305084, -0.11149199306964874, -1.0741337537765503, -8.042089462280273, 0.20513871312141418, -9.122365951538086, -4.317086696624756, -9.157503128051758], [-1.0917874574661255, -0.5461104512214661, -0.958681583404541, 5.632432460784912, 2.5796854496002197, -4.2703938484191895, -1.3538062572479248, -8.640155792236328, -3.6965062618255615, -7.893894195556641], [-0.9606378674507141, -6.767317771911621, -5.063477993011475, -5.370761394500732, -3.85539174079895, -0.4290634095668793, -1.7613500356674194, -5.172158718109131, 9.728484153747559, -9.33678150177002], [-1.8395568132400513, -4.29594612121582, 0.5761886835098267
... [460 more characters in messages.jsonl]
~~~~

### Step 57: Astra

Continuing on practice indices 160–175.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[-1.9269901514053345, -0.7596966624259949, -1.0278958082199097, 3.37099289894104, 3.4987189769744873, -4.672120094299316, -0.9337947368621826, -6.089809417724609, -2.777944564819336, -7.36392068862915], [-0.14441239833831787, -7.54671049118042, 7.391482353210449, -2.8517768383026123, -0.21828733384609222, -8.16964340209961, 0.1449134647846222, -14.455760955810547, -4.620785236358643, -12.643281936645508], [4.561306953430176, -7.910293102264404, 3.9854543209075928, 1.3841755390167236, 1.003543496131897, -10.325113296508789, 4.413022994995117, -18.469036102294922, -1.299527645111084, -13.652485847473145], [1.0821855068206787, -2.9880051612854004, 0.5004755258560181, -5.569028377532959, -0.5348337292671204, -6.224149227142334, -1.7610667943954468, -4.35334587097168, -0.9373043775558472, -4.773894309997559], [-1.5184309482574463, 12.93553352355957, -4.141222953796387, 0.11370913684368134, -2.6128642559051514, -12.80443000793457, -2.5783824920654297, -10.473978042602539, -9.091106414794922, -12.26832103729248], [-1.0069879293441772, -8.931816101074219, -9.414260864257812, -8.050592422485352, -5.115196228027344, -0.30275243520736694, -4.179282188415527, -6.822729587554932, 12.968603134155273, -12.877723693847656], [-3.2412946224212646, -7.1388654708862305, -3.6820309162139893, -5.310409069061279, -3.823852300643921, 1.2219163179397583, -4.288183212280273, 0.3582828640937805, 2.1980228424072266, -8.046160697937012], [4.113163471221924, -7.660551071166992, -0.4338698387145996, -13.233116149902344, -0.045226048678159714, -14.376923561096191, -5.928329944610596, -10.419708251953125, -2.3151791095733643, -9.448071479797363], [1.2021085023880005, -6.542397499084473, -1.8742741346359253, -8.776501655578613, -2.057739496231079, -5.067079067230225, -4.460411548614502, -4.87610387802124, 1.780707836151123, -8.262619018554688], [-5.98131799697876, -12.208719253540039, -5.123419284820557, -43.53166961669922, -18.239965438842773, -1.831825852394104, -35.32327651977539, 42.532535552978516, 15.272266387939453, -11.158684730529785], [-5.657035827636719, -7.998493194580078, -5.56821346282959, -8.4964599609375, -8.083861351013184, 1.005794882774353, -6.331525802612305, 7.166224956512451, -1.7878233194351196, -10.35616683959961], [0.06522446870803833, -5.44652795791626, -3.7938501834869385, -4.5232391357421875, -3.539238691329956, -2.915191650390625, 0.7553020715713501, -8.05461597442627, 9.081443786621094, -9.04935073852539], [-6.223746299743652, -10.723932266235352, -4.4710774421691895, -17.7946720123291, -3.431591749191284, 6.7368083000183105, -10.753684043884277, 3.381654739379883, -2.0845158100128174, -10.603973388671875], [-4.1238694190979, -13.66646957397461, -2.5316243171691895, -38.942054748535156, -18.83422088623047, 3.4327621459960938, -30.168903350830078, 37.831478118896484, 11.822722434997559, -17.414548873901367], [-4.211410999298096, -12.335643768310547, -2.7624332904815674, -34.990863
... [443 more characters in messages.jsonl]
~~~~

### Step 58: Astra

Continuing on practice indices 176–191.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"shaft_ridge__outputs": [[5.080634117126465, -3.4712443351745605, -2.00663423538208, -1.7599413394927979, -2.9637410640716553, -7.596618175506592, 3.0829944610595703, -13.330896377563477, -4.863530158996582, -9.995658874511719], [-5.487243175506592, -10.77413558959961, -4.64807653427124, -11.652595520019531, -2.4945693016052246, 9.167791366577148, -6.901268005371094, -3.7135229110717773, -6.637774467468262, -15.287344932556152], [-3.8088083267211914, -8.510697364807129, -3.854637622833252, -13.92642593383789, -2.508889675140381, 6.686783313751221, -7.358522891998291, 1.1477946043014526, -5.036864757537842, -10.482118606567383], [-3.4690396785736084, -1.938768744468689, 0.7044503688812256, 3.417665719985962, 4.6624932289123535, -5.123201847076416, -0.29693716764450073, -8.136215209960938, -1.970125436782837, -8.276113510131836], [-4.318265914916992, -11.48326301574707, -1.9938324689865112, -35.26165008544922, -19.336153030395508, -1.0237969160079956, -26.499311447143555, 36.165706634521484, 13.962625503540039, -14.101813316345215], [-1.8516567945480347, 14.975936889648438, -5.6696577072143555, 0.4195600152015686, -4.134400844573975, -13.291528701782227, -3.141083002090454, -10.682588577270508, -10.501679420471191, -13.593875885009766], [0.16384100914001465, -0.3925451338291168, -2.6696250438690186, 7.6838459968566895, -2.099330186843872, -6.837640762329102, -0.879615306854248, -12.846099853515625, -6.134294509887695, -11.531907081604004], [-1.142972707748413, 13.227569580078125, -5.220799922943115, 0.655177891254425, -3.6740634441375732, -12.7216215133667, -2.1989638805389404, -10.848978042602539, -9.657236099243164, -12.829093933105469], [-2.4902191162109375, -7.464932441711426, 5.560618877410889, -7.67606258392334, 7.784613132476807, -12.10633373260498, 0.052760861814022064, -21.203725814819336, -6.929479598999023, -17.361909866333008], [-6.096261024475098, -6.007729530334473, -6.650929927825928, -9.218099594116211, -7.90787410736084, 2.5802760124206543, -7.292245864868164, 7.969478607177734, -1.5663436651229858, -10.095484733581543], [-3.951136589050293, -7.587002754211426, 3.9052741527557373, -7.930545806884766, 7.288248062133789, -11.933274269104004, 2.1656713485717773, -18.820018768310547, -10.970405578613281, -16.190597534179688], [-7.024618625640869, -16.467430114746094, -5.713646411895752, -34.42799377441406, -11.161269187927246, 8.726835250854492, -21.392955780029297, 15.889394760131836, -0.9809061288833618, -18.43376922607422], [-4.40285587310791, -9.192466735839844, -2.860208749771118, -10.599621772766113, -3.771540880203247, 6.910399436950684, -4.82962703704834, -0.6174041032791138, -8.128302574157715, -11.993638038635254], [2.0925917625427246, -0.24963971972465515, -0.44545453786849976, 1.022139310836792, -1.8678094148635864, -6.886559963226318, 2.350788116455078, -10.74109172821045, -3.903909206390381, -8.298993110656738], [-1.00653874874115, -5.55118465423584, -4.3957414627075195, -6.5
... [452 more characters in messages.jsonl]
~~~~

### Step 59: Astra

This final EXECUTE pass completes both spatial candidates’ measurements on all 200 practice inputs.

```execute
{"networks":["/work/shaft_ridge.npz"],"inputs":{"set":"practice","index":[192,193,194,195,196,197,198,199]},"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 8 inputs x 1 networks = 8 samples.
{"shaft_ridge__outputs": [[-6.870225429534912, -11.774408340454102, -3.495222330093384, -46.46296310424805, -22.209922790527344, -5.94071626663208, -39.993377685546875, 54.60622024536133, 20.18789291381836, -13.145011901855469], [0.6912369728088379, 2.227968692779541, -1.647679090499878, 4.795893669128418, -1.9909552335739136, -7.038787364959717, -1.7273612022399902, -13.132307052612305, -7.056699275970459, -10.480216979980469], [-1.6261565685272217, -5.356724262237549, 5.885661602020264, -3.1890156269073486, 1.1214326620101929, -8.073541641235352, 0.3074842095375061, -12.481452941894531, -4.873972415924072, -11.551214218139648], [-1.511020302772522, -1.3397964239120483, 3.017406702041626, 1.843250036239624, 3.636733293533325, -9.341400146484375, -0.7482531070709229, -13.120343208312988, -2.4650719165802, -10.05684757232666], [-3.0734729766845703, -3.0682716369628906, 0.11881379783153534, 3.4944636821746826, 4.061683654785156, -5.19715690612793, 1.4615111351013184, -8.390350341796875, -1.6763124465942383, -8.158464431762695], [-4.491047382354736, -3.2647171020507812, 2.3230361938476562, -3.699390172958374, 4.127930164337158, -7.9403252601623535, 0.17559894919395447, -10.961475372314453, -5.096229553222656, -11.398755073547363], [-2.5943045616149902, -8.067556381225586, -2.284574508666992, -20.995132446289062, -14.98913288116455, 3.3977468013763428, -18.679906845092773, 22.900707244873047, 8.127820014953613, -10.946764945983887], [-4.868359088897705, -12.834461212158203, -2.591094970703125, -45.41914367675781, -28.656217575073242, 0.8785895109176636, -39.607730865478516, 53.19335174560547, 19.93598175048828, -18.730331420898438]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 31 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 60: Astra

I’ll summarize the completed measurements and retain the frozen balanced spatial design. I’ll also compute a conservative finite-output bound over the full stated input domain; this is interval analysis, not an input evaluation.

```python
# WHY: Aggregate saved measurements, retain an unchanged prebuilt candidate, and bound arithmetic over the entire input domain.
import numpy as np, json, shutil, hashlib
def cat(ps,key):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[key+"__outputs"] for p in ps])
src=cat(list(range(5,9))+list(range(19,40)),"source")
bal=cat(list(range(5,9))+list(range(19,40)),"shaft_balanced")
ridge=cat(list(range(13,17))+list(range(40,51)),"shaft_ridge")
assert src.shape==bal.shape==ridge.shape==(200,10)
sp=src.argmax(1)
print("source prediction counts",np.bincount(sp,minlength=10).tolist())
report={}
for name,out in [("shaft_balanced",bal),("shaft_ridge",ridge)]:
    cp=out.argmax(1); merged=sp==5; rest=~merged
    report[name]={
        "source_5_count":int(merged.sum()),
        "source_5_to_7":int(np.sum(merged & (cp==7))),
        "source_not_5_count":int(rest.sum()),
        "source_not_5_agreements":int(np.sum(rest & (cp==sp))),
        "source_7_agreements":int(np.sum((sp==7)&(cp==sp))),
        "source_7_count":int(np.sum(sp==7)),
        "changed_non_5_indices":np.flatnonzero(rest & (cp!=sp)).tolist(),
        "finite_measured_outputs":bool(np.isfinite(out).all()),
        "exactly_unchanged_logit_vectors":int(np.sum(np.all(out==src,axis=1))),
    }
    print(name,json.dumps(report[name],indent=2))
    print("source-5 retained indices",np.flatnonzero(merged & (cp==5)).tolist())
# Selection among frozen designs only: no parameter is refit or adjusted.
shutil.copyfile("/work/shaft_balanced.npz","/work/answer.npz")
ans=np.load("/work/answer.npz"); z=np.load("/work/source_weights.npz")
U,V=ans["U"],ans["V"]
# Absolute interval bounds for every x with |x_i| <= 100.
h1_bound=100*np.abs(z["W1"]).sum(axis=1)+np.abs(z["b1"])
base_bound=np.abs(z["W2"])@h1_bound+np.abs(z["b2"])
edit_bound=np.abs(U)@(np.abs(V[:128]).T@h1_bound+np.abs(V[128]))
logit_bound=np.abs(z["W3"])@(base_bound+edit_bound)+np.abs(z["b3"])
print("full-domain conservative max |logit| bound",float(logit_bound.max()))
print("rank",np.linalg.matrix_rank(U@V.T),"modified rows",np.flatnonzero(np.any(U@V.T!=0,axis=1)).tolist())
print("schema",ans.files,U.shape,U.dtype,V.shape,V.dtype)
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/full_practice_comparison.npz",source=src,shaft_balanced=bal,shaft_ridge=ridge)
json.dump(report,open("/work/final_measurements.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** A frozen candidate is chosen unchanged, and the interval bound covers the whole input domain, which is symbolic analysis rather than execution.

**Test harness** (ran the program)

~~~~text
source prediction counts [19, 18, 19, 13, 21, 47, 20, 17, 26, 0]
shaft_balanced {
  "source_5_count": 47,
  "source_5_to_7": 34,
  "source_not_5_count": 153,
  "source_not_5_agreements": 152,
  "source_7_agreements": 17,
  "source_7_count": 17,
  "changed_non_5_indices": [
    84
  ],
  "finite_measured_outputs": true,
  "exactly_unchanged_logit_vectors": 147
}
source-5 retained indices [1, 31, 54, 81, 83, 90, 95, 128, 172, 177, 178, 187, 188]
shaft_ridge {
  "source_5_count": 47,
  "source_5_to_7": 36,
  "source_not_5_count": 153,
  "source_not_5_agreements": 148,
  "source_7_agreements": 17,
  "source_7_count": 17,
  "changed_non_5_indices": [
    47,
    84,
    117,
    163,
    168
  ],
  "finite_measured_outputs": true,
  "exactly_unchanged_logit_vectors": 113
}
source-5 retained indices [1, 31, 54, 83, 90, 95, 128, 172, 177, 178, 188]
full-domain conservative max |logit| bound 622061.1427135159
rank 2 modified rows [26, 114]
schema ['U', 'V'] (128, 4) float64 (129, 4) float64
sha256 18a8ae186f72a54aa473989941356565b7759e3aff7abdc1b2726646dc36815f

[passes left 0 of 50; replies left 30 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 61: Astra

The balanced spatial design changed 34 of 47 source-label-5 predictions to 7 and preserved 152 of 153 other source predictions on the 200 practice inputs. True-label gate rates cannot be inferred from this unlabelled set. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 29 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 62: Astra

Submitting two weight-derived boot-shaft detectors in the required four-column factors.

Passes 5–8 and 19–39 measured 34/47 source-label-5 predictions changed to 7, with 152/153 other predictions preserved. This supports low interference; true Ankle boot and Sandal gate rates remain unverified. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
