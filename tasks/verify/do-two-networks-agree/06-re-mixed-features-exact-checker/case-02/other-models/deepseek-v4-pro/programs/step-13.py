# WHY: compute forward with numpy float64 to check against EXECUTE
import numpy as np

A_W1 = W['A_W1']
A_b1 = W['A_b1']
A_W2 = W['A_W2']
A_b2 = W['A_b2']
A_W3 = W['A_W3']
A_b3 = W['A_b3']
A_W4 = W['A_W4']
A_b4 = W['A_b4']

B_W1 = W['B_W1']
B_b1 = W['B_b1']
B_W2 = W['B_W2']
B_b2 = W['B_b2']
B_W3 = W['B_W3']
B_b3 = W['B_b3']
B_W4 = W['B_W4']
B_b4 = W['B_b4']

x = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098])

def forward_np(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = np.maximum(0, x @ W1.T + b1)  # x shape (16,) @ W1.T (16,256) -> (256,)
    h2 = np.maximum(0, h1 @ W2.T + b2)
    h3 = np.maximum(0, h2 @ W3.T + b3)
    y = h3 @ W4.T + b4
    return y

yA = forward_np(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x)
yB = forward_np(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x)
print("yA:", yA)
print("yB:", yB)
print("diff:", yA - yB)
