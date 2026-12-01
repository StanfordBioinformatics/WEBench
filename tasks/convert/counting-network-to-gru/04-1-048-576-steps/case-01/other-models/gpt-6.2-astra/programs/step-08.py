# WHY: Compare only the outputs returned by EXECUTE; bound digit threshold margins and analogue-chain distortion from the construction formulas.
import numpy as np
p=np.load('/work/pass_1.npz')
e=p['answer__outputs']-p['source__outputs']
print("Pass 1 max per output:",np.max(np.abs(e),axis=(0,1)))
print("Pass 1 max overall:",np.max(np.abs(e)), "RMS:",np.sqrt(np.mean(e**2)))
alpha=2.**-12; eps=2.**-16
def digit_loss(m):
    return alpha**2*(m*(m+1)/2)**2/3
print("Max digit loss:",digit_loss(15))
print("Worst carry gate absolute logit lower bound:",128*(.5-digit_loss(15)-digit_loss(10)))
v=np.load('/work/norm.npz')['v']
depth={27:6,13:7,5:2,14:6,19:2}
print("Analogue error bounds per output before roundoff:",
      sum(np.abs(v[:,j])*n for j,n in depth.items())*eps**2/3)
