# WHY: Analyze EXECUTE results for the already-constructed GRU.
import numpy as np
R = np.load("/work/pass_1.npz")
print("Saved arrays:",R.files)
ys, yg = R["source__outputs"], R["answer__outputs"]
hs, hg = R["source__state"], R["answer__state"]
D = np.load("/work/canonical.npz")
S = hs / D["scales"][None,None,:]
P = np.load("/work/design_parameters.npz")
auto, eps, delta = P["auto"], float(P["eps"]), float(P["delta"])
err = np.abs(yg-ys)
print("Maximum output error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((yg-ys)**2)))
print("Automaton max difference:",np.max(np.abs(hg[:,:,:16]-S[:,:,auto])))
print("Pulse 1 max difference:",np.max(np.abs(hg[:,:,19]-S[:,:,32])))
print("Pulse 2 max difference:",np.max(np.abs(hg[:,:,21]-S[:,:,8])))
print("Pulse counts:",S[:,:,32].sum(axis=1),S[:,:,8].sum(axis=1))
for g,q,p,M in [(18,41,32,85),(20,16,8,109)]:
    diff = (S[:,:,q]-M*S[:,:,p])-hg[:,:,g]/delta
    print("Modulo-counter difference range:",g,diff.min(),diff.max())
for g,expected in [
    (24,S[:,:,3]-S[:,:,2]),
    (25,S[:,:,4]-S[:,:,13]),
    (26,S[:,:,24]+S[:,:,28]-S[:,:,27]-S[:,:,7]),
    (27,S[:,:,0]+S[:,:,25]-S[:,:,36]-S[:,:,39]),
    (28,S[:,:,15]+S[:,:,30]-S[:,:,20]-S[:,:,19])
]:
    print("Analogue state",g,"max difference:",
          np.max(np.abs(hg[:,:,g]/eps-expected)))
