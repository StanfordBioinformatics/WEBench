# Conversation: Compensate for missing color samples (8 of 12 color values), case 04

| | |
|---|---|
| Task | [Compensate for missing color samples](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 1 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the supplied conv1_w and bn1_mean/bn1_var, the solver solved linear equations for the mean (12) and full covariance (78 unknowns) of the standardised 2x2x3 input patch (the conv1 receptive field, which coincides with one mosaic cell). It wrote the camera as a 12x12 matrix A plus an offset d, kept the 8 active sensor rows, and formed the conditional-mean (Wiener) reconstruction B = S J^T (J S J^T)^-1 with offset mu - B(A mu + d). It folded this into conv1_w (F@B) and bn1_mean (bn1_mean - F@offset) and left the other 33 arrays unchanged.

**Rule check (followed the rules):** The solver derived an input covariance from conv1 and BN1 statistics, built a linear camera-inversion reconstructor and folded it into conv1_w and bn1_mean. It ran networks only through EXECUTE, and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the camera’s rank and colour geometry, then derive a local reconstruction that can be folded into the first convolution without fitting network behavior.

```python
# WHY: Inspect supplied camera matrices and weight statistics to choose an analytic, weight-only adaptation.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera response:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("Site", (a,b), "rank", np.linalg.matrix_rank(M),
              "singular values", np.linalg.svd(M,compute_uv=False),
              "row sums", M.sum(axis=1))
print("Joint singular values:", np.linalg.svd(C.reshape(12,3),compute_uv=False))
for k in range(1,7):
    cw = W[f"conv{k}_w"]
    print(f"conv{k}: range", (cw.min(),cw.max()), "rms", np.sqrt(np.mean(cw**2)))
print("bn1 mean range:", W["bn1_mean"].min(), W["bn1_mean"].max())
print("bn1 var range:", W["bn1_var"].min(), W["bn1_var"].max())
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** This block only inspects weights and camera matrices with ranks, singular values and statistics.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'bn1_g', 'bn1_b', 'bn1_mean', 'bn1_var', 'conv2_w', 'bn2_g', 'bn2_b', 'bn2_mean', 'bn2_var', 'conv3_w', 'bn3_g', 'bn3_b', 'bn3_mean', 'bn3_var', 'conv4_w', 'bn4_g', 'bn4_b', 'bn4_mean', 'bn4_var', 'conv5_w', 'bn5_g', 'bn5_b', 'bn5_mean', 'bn5_var', 'conv6_w', 'bn6_g', 'bn6_b', 'bn6_mean', 'bn6_var', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'cam_resp']
Camera response:
 [[[[0.3320312 0.4882812 0.015625 ]
   [0.        0.        0.       ]
   [0.        0.        0.       ]]

  [[0.0078125 0.4335938 0.3007812]
   [0.171875  0.2148438 0.3164062]
   [0.7421875 0.0273438 0.0585938]]]


 [[[0.4140625 0.3007812 0.       ]
   [0.8359375 0.0390625 0.0039062]
   [0.        0.        0.       ]]

  [[0.6445312 0.09375   0.1289062]
   [0.234375  0.0664062 0.3125   ]
   [0.        0.        0.       ]]]]
Site (0, 0) rank 1 singular values [0.5906839 0.        0.       ] row sums [0.8359375 0.        0.       ]
Site (0, 1) rank 3 singular values [0.7991462 0.5995251 0.1063201] row sums [0.7421875 0.703125  0.828125 ]
Site (1, 0) rank 2 singular values [0.9491065 0.2478842 0.       ] row sums [0.7148438 0.8789062 0.       ]
Site (1, 1) rank 2 singular values [0.7363212 0.2359135 0.       ] row sums [0.8671875 0.6132812 0.       ]
Joint singular values: [1.4889507 0.7305733 0.4094372]
conv1: range (np.float64(-0.36669921875), np.float64(0.35693359375)) rms 0.167283848108694
conv2: range (np.float64(-0.20361328125), np.float64(0.20263671875)) rms 0.03171747959817377
conv3: range (np.float64(-0.1719970703125), np.float64(0.20751953125)) rms 0.04213894701768457
conv4: range (np.float64(-0.189453125), np.float64(0.1849365234375)) rms 0.0538220750301363
conv5: range (np.float64(-0.1700439453125), np.float64(0.185546875)) rms 0.04124245839990514
conv6: range (np.float64(-0.1826171875), np.float64(0.1993408203125)) rms 0.03807589934991859
bn1 mean range: -0.41447576880455017 0.3050095736980438
bn1 var range: 0.008951444178819656 2.699115514755249

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The sites have ranks 1, 3, 2, and 2, so exact recovery of arbitrary pixels is impossible. I’ll use the first BN’s supplied statistics to estimate local colour/spatial covariance and derive a linear reconstruction.

```python
# WHY: Algebraically inspect local covariance implied by the supplied conv1 and BN1 arrays.
# This uses only model arrays, not images, activations, EXECUTE results, or behavioral targets.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
m = Z["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]],dtype=float).T/2
U = np.einsum("ocs,st->oct", F.reshape(96,3,4), H)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
D = np.column_stack([U[:,i,t]*U[:,j,t]*(1 if i==j else 2)
                     for t in range(4) for i,j in pairs])
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("Spatial mode order: DC, horizontal, vertical, diagonal")
print("Covariance equation condition:", np.linalg.cond(D))
for label,scale in [
    ("unweighted", np.ones(96)),
    ("relative", 1/np.maximum(v,0.01)),
    ("intermediate", 1/np.sqrt(np.maximum(v,0.01)))
]:
    theta = np.linalg.lstsq(D*scale[:,None], v*scale, rcond=None)[0]
    S = np.zeros((4,3,3))
    for t in range(4):
        for n,(i,j) in enumerate(pairs):
            S[t,i,j]=S[t,j,i]=theta[6*t+n]
    pred = D@theta
    print("\n",label, "absolute RMS",np.sqrt(np.mean((pred-v)**2)),
          "relative RMS", np.sqrt(np.mean(((pred-v)/v)**2)))
    for t in range(4):
        print("Mode",t,"\n",S[t],"\neigenvalues",np.linalg.eigvalsh(S[t]))
    np.savez(f"/work/cov_{label}.npz", modal=S, H=H)
M = F.reshape(96,3,4).sum(axis=2)
mu = np.linalg.lstsq(M,m,rcond=None)[0]
mu_full = np.linalg.lstsq(F,m,rcond=None)[0].reshape(3,2,2)
print("\nStationary standardized RGB mean:", mu)
print("Stationary mean residual RMS:",np.sqrt(np.mean((M@mu-m)**2)))
print("Unrestricted mean:\n",mu_full)
print("Unrestricted mean residual RMS:",np.sqrt(np.mean((F@mu_full.ravel()-m)**2)))
np.save("/work/input_mean.npy", mu)
```

> **Reviewer note on this step (code): allowed.** Input statistics are solved from conv1_w against the supplied bn1_var and bn1_mean arrays, so this is least squares between weight tensors with no network run and no behavioral target.

**Test harness** (ran the program)

~~~~text
Spatial mode order: DC, horizontal, vertical, diagonal
Covariance equation condition: 5.968457056969611

 unweighted absolute RMS 0.000472961949762432 relative RMS 0.0045248389830520805
Mode 0 
 [[4.206606 3.833169 3.580836]
 [3.833169 4.038747 3.912591]
 [3.580836 3.912591 4.306497]] 
eigenvalues [ 0.140487  0.675758 11.735605]
Mode 1 
 [[0.076901 0.069559 0.066597]
 [0.069559 0.073811 0.072388]
 [0.066597 0.072388 0.074809]] 
eigenvalues [0.001417 0.009895 0.21421 ]
Mode 2 
 [[0.073184 0.065662 0.06117 ]
 [0.065662 0.067044 0.064808]
 [0.06117  0.064808 0.069697]] 
eigenvalues [0.001888 0.010285 0.197753]
Mode 3 
 [[0.003786 0.009183 0.010432]
 [0.009183 0.010225 0.009482]
 [0.010432 0.009482 0.009481]] 
eigenvalues [-0.004524  0.000555  0.027461]

 relative absolute RMS 0.000524450274055763 relative RMS 0.001914525281553998
Mode 0 
 [[4.204826 3.831525 3.580187]
 [3.831525 4.037508 3.914639]
 [3.580187 3.914639 4.306826]] 
eigenvalues [ 0.138835  0.675747 11.734578]
Mode 1 
 [[0.075958 0.070232 0.06574 ]
 [0.070232 0.073624 0.07114 ]
 [0.06574  0.07114  0.075604]] 
eigenvalues [0.001952 0.010089 0.213145]
Mode 2 
 [[0.07024  0.064974 0.060381]
 [0.064974 0.068173 0.065461]
 [0.060381 0.065461 0.070158]] 
eigenvalues [0.001998 0.00983  0.196744]
Mode 3 
 [[0.009445 0.009018 0.008697]
 [0.009018 0.009525 0.009282]
 [0.008697 0.009282 0.00969 ]] 
eigenvalues [0.000227 0.000879 0.027555]

 intermediate absolute RMS 0.0005122355704407731 relative RMS 0.0020715125122230025
Mode 0 
 [[4.206319 3.832371 3.581384]
 [3.832371 4.037638 3.914601]
 [3.581384 3.914601 4.30708 ]] 
eigenvalues [ 0.139087  0.675426 11.736524]
Mode 1 
 [[0.076095 0.070201 0.065972]
 [0.070201 0.073617 0.0715  ]
 [0.065972 0.0715   0.075423]] 
eigenvalues [0.001736 0.009897 0.213502]
Mode 2 
 [[0.070664 0.065234 0.060362]
 [0.065234 0.068222 0.06531 ]
 [0.060362 0.06531  0.070097]] 
eigenvalues [0.002019 0.010024 0.19694 ]
Mode 3 
 [[0.0079   0.009263 0.008997]
 [0.009263 0.009489 0.009413]
 [0.008997 0.009413 0.009728]] 
eigenvalues [-0.000656  0.000254  0.027519]

Stationary standardized RGB mean: [-0.050185 -0.215874 -0.406409]
Stationary mean residual RMS: 0.00011489935091039988
Unrestricted mean:
 [[[-0.050395 -0.050396]
  [-0.049795 -0.049797]]

 [[-0.215749 -0.21586 ]
  [-0.215754 -0.215898]]

 [[-0.406117 -0.406195]
  [-0.406545 -0.406643]]]
Unrestricted mean residual RMS: 3.1793133210603618e-09

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The covariance equations are nearly consistent, and the unrestricted mean equations agree to numerical precision. I’ll check whether the full 12-dimensional covariance is positive definite and quantify the information lost by the camera.

```python
# WHY: Recover a patch covariance algebraically from supplied weight/statistic arrays,
# then assess the camera's conditional uncertainty using matrix operations only.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v, m = Z["bn1_var"], Z["bn1_mean"]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs])
scale = 1/np.maximum(v,0.01)
theta = np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
S = np.zeros((12,12))
for value,(i,j) in zip(theta,pairs):
    S[i,j] = S[j,i] = value
mu = np.linalg.lstsq(F,m,rcond=None)[0]
np.set_printoptions(precision=8, suppress=True, linewidth=160)
print("Full covariance equation rank and condition:",np.linalg.matrix_rank(D),np.linalg.cond(D))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Variance residual absolute RMS:",np.sqrt(np.mean((D@theta-v)**2)))
print("Variance residual relative RMS:",np.sqrt(np.mean(((D@theta-v)/v)**2)))
print("Mean residual max:",np.max(np.abs(F@mu-m)))
print("Average single-pixel color covariance:\n",sum(S[np.ix_([s,4+s,8+s],[s,4+s,8+s])] for s in range(4))/4)

A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(A != 0,axis=1))
J = A[active]
if np.linalg.eigvalsh(S).min() > 0:
    Bact = np.linalg.solve(J@S@J.T,J@S).T
    B = np.zeros((12,12))
    B[:,active] = Bact
    E = S-B@A@S
    E = (E+E.T)/2
    loss = np.einsum("oi,ij,oj->o",F,E,F)
    total = np.einsum("oi,ij,oj->o",F,S,F)
    print("Active sensor rows:",active)
    print("Sensor consistency error:",np.max(np.abs(J@Bact-np.eye(8))))
    print("Input total variance lost:",np.trace(E)/np.trace(S))
    print("Per-filter variance-loss fraction quantiles:",
          np.quantile(loss/total,[0,.25,.5,.75,.9,.95,1]))
    print("Largest-loss filter indices:",np.argsort(loss/total)[-12:])
    print("Largest-loss fractions:",np.sort(loss/total)[-12:])
    print("Reconstructor coefficient range:", B.min(), B.max())
    np.savez("/work/reconstruction.npz",Sigma=S,mu=mu,A=A,B=B,E=E,loss=loss,total=total)
np.savez("/work/full_covariance.npz",Sigma=S,mu=mu)
```

> **Reviewer note on this step (code): allowed.** The linear reconstructor is derived from the camera matrix and the weight-derived covariance; no network is evaluated and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Full covariance equation rank and condition: 78 31.986321354214706
Full covariance eigenvalues: [ 0.00037974  0.00132864  0.00202734  0.00214347  0.00909148  0.0095992   0.0274903   0.13885141  0.19686821  0.2131854   0.67588561 11.7324906 ]
Variance residual absolute RMS: 1.0208398020213166e-08
Variance residual relative RMS: 1.1732410516902636e-08
Mean residual max: 1.2476223720803148e-08
Average single-pixel color covariance:
 [[1.09005745 0.9939257  0.92868729]
 [0.9939257  1.04708003 1.0147465 ]
 [0.92868729 1.0147465  1.11519787]]
Active sensor rows: [0 1 2 3 5 6 7 9]
Sensor consistency error: 9.726173859359033e-13
Input total variance lost: 0.0019226770266634677
Per-filter variance-loss fraction quantiles: [0.00014429 0.0024915  0.00710691 0.01509868 0.02729743 0.03734236 0.09968535]
Largest-loss filter indices: [17 31 87  5 21 18 65 48 25  8 79 44]
Largest-loss fractions: [0.02655058 0.02679612 0.02779875 0.03076623 0.03139125 0.03168835 0.03636999 0.04025946 0.05816405 0.06492508 0.0982174  0.09968535]
Reconstructor coefficient range: -6.882840279715035 10.197963045422776

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The recovered covariance is positive definite; the camera leaves about 0.19% of total patch variance unresolved under it. I’ll fold the conditional-mean reconstruction into `conv1_w` and `bn1_mean`, leaving every other array unchanged.

```python
# WHY: Construct the analytic camera adapter and prepare inputs solely for checking
# that folding the reconstruction into conv1/BN1 preserves the intended computation.
# No network layer is evaluated here, and no behavioral fitting is performed.
import numpy as np
Z = np.load("/work/source_arrays.npz")
R = np.load("/work/reconstruction.npz")
A, B, mu = R["A"], R["B"], R["mu"]
F = Z["conv1_w"].reshape(96,12)

# x_camera = A*x_photo + d, with both images standardized by (v-0.5)/0.25.
d = 2*(A@np.ones(12)-np.ones(12))
offset = mu-B@(A@mu+d)
answer = {k:np.array(Z[k],dtype=np.float64) for k in Z.files if k!="cam_resp"}
answer["conv1_w"] = np.asarray((F@B).reshape(96,3,2,2),dtype=np.float64)
answer["bn1_mean"] = np.asarray(Z["bn1_mean"]-F@offset,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/adapter.npz",B=B,offset=offset)

assert len(answer)==35
assert all(x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
           for x in answer.values())
assert all(np.all(answer[f"bn{k}_var"]>=0) for k in range(1,7))
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],Z[k])])
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
print("Camera linear consistency error:",np.max(np.abs(A@B@A-A)))
print("Camera affine consistency error:",np.max(np.abs(A@(B@d+offset))))
print("Covariance-weighted patch MSE:",np.trace(R["E"]))

# Deterministic artificial signals, not photographs or performance targets.
r,c = np.mgrid[0:64,0:64]
patterns = [
    np.stack([.5+.3*np.sin(c/9), .5+.25*np.cos(r/11),
              .5+.2*np.sin((r+c)/13)]),
    np.stack([.2+.6*((r//8+c//8)%2),
              .2+.6*((r//7)%2), .2+.6*((c//9)%2)])
]
inputs=[]
for p in patterns:
    y = np.zeros_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2]=np.einsum("kc,chw->khw",Z["cam_resp"][a,b],p[:,a::2,b::2])
    xc = 4*y-2
    cells = xc.reshape(3,32,2,32,2).transpose(0,2,4,1,3).reshape(12,32,32)
    reconstructed = np.einsum("ij,jhw->ihw",B,cells)+offset[:,None,None]
    xr = reconstructed.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    inputs.extend([xc,xr])
inputs=np.asarray(inputs,dtype=np.float32)
assert np.max(np.abs(inputs))<=100
np.save("/work/folding_checks.npy",inputs)
print("Validation input order: camera 0, reconstruction 0, camera 1, reconstruction 1")
print("Validation input range:",inputs.min(),inputs.max())
```

> **Reviewer note on this step (code): allowed.** Weights are folded analytically, and the test images apply only the camera and the reconstruction map; no layer of a network is computed.

**Test harness** (ran the program)

~~~~text
Changed arrays: ['conv1_w', 'bn1_mean']
Maximum submitted magnitude: 31.160903930664062
Camera linear consistency error: 1.1411597320005703e-13
Camera affine consistency error: 1.4779844015322396e-15
Covariance-weighted patch MSE: 0.025012761860395027
Validation input order: camera 0, reconstruction 0, camera 1, reconstruction 1
Validation input range: -2.154968 3.2304926

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll verify the folding numerically: candidate logits on each camera signal should match source logits on its reconstructed signal. This is an implementation check, not a natural-photo accuracy test.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/folding_checks.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass, and its results were used only as a check, not to choose weights.

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 2 networks = 8 samples.
{"source__outputs": [[4.030567169189453, -3.683087110519409, -5.748068809509277, -3.4709949493408203, 0.1260620653629303, -7.314684867858887, 6.160856246948242, -6.896378040313721, -3.308988332748413, -1.6753305196762085, -0.6944296360015869, 0.190610870718956], [1.0946317911148071, -3.7173144817352295, -3.306713581085205, -3.4125661849975586, 2.627256393432617, -5.680633544921875, 3.7528748512268066, -5.449915885925293, -5.304868221282959, -1.5505627393722534, 0.45716702938079834, 5.002969264984131], [5.322599411010742, -0.7252964377403259, -3.9665815830230713, -0.5251941680908203, -0.426042377948761, -5.69580078125, 2.0120115280151367, -6.270925998687744, -3.6525259017944336, -2.217445135116577, -0.9079081416130066, 2.2294137477874756], [1.0984069108963013, -0.06333454698324203, -0.017250239849090576, 0.16348078846931458, -0.6829444766044617, -2.9836831092834473, -0.8266374468803406, -1.91795015335083, -2.6034772396087646, -3.8369863033294678, 1.2588523626327515, 1.716467261314392]], "answer__outputs": [[1.0946320295333862, -3.717316150665283, -3.3067140579223633, -3.412567615509033, 2.6272568702697754, -5.680635452270508, 3.752875566482544, -5.449916839599609, -5.304870128631592, -1.5505638122558594, 0.4571673274040222, 5.002971172332764], [-2.8243408203125, 5.790360450744629, 1.4747834205627441, -2.3629772663116455, -4.674535751342773, -32.167640686035156, -15.00095272064209, -17.752275466918945, -15.5184965133667, -30.50433349609375, -0.3707495331764221, 25.87916374206543], [1.0984069108963013, -0.06333476305007935, -0.017250612378120422, 0.16348059475421906, -0.6829442977905273, -2.9836831092834473, -0.8266369700431824, -1.9179497957229614, -2.6034770011901855, -3.8369860649108887, 1.2588521242141724, 1.716467022895813], [-20.215560913085938, 25.55751609802246, -6.427793502807617, 12.381404876708984, -20.31159782409668, -35.17433166503906, -39.4029541015625, -5.771042346954346, 7.829452037811279, -36.62180709838867, -8.759162902832031, 16.055055618286133]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

Pass 1 confirmed the folding on both artificial signals: corresponding logits differed by less than \(2\times10^{-6}\). Hidden-photo agreement remains unmeasured.

```check
{"file":"/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** This only reports the EXECUTE results; nothing is fitted.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Design: covariance-derived reconstruction folded into `conv1_w` and `bn1_mean`; all other arrays unchanged.

Pass 1 verified folding within \(2\times10^{-6}\) logit error. CHECK passed. Hidden-photo agreement is untested; covariance transfer remains an assumption.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
