# WHY: Construct an algebraically exact merged head for every nonnegative pooled feature vector.
import numpy as np
S = np.load("/work/source_weights.npz")
Uout = np.zeros((60, 128), dtype=np.float64)
bout = np.zeros(60, dtype=np.float64)
Vout = np.zeros((18, 60), dtype=np.float64)
cout = np.zeros(18, dtype=np.float64)
cursor = 0

for head, offset in (("A", 0), ("B", 9)):
    U = S[head+"_fc1_w"]
    b = S[head+"_fc1_b"]
    V = S[head+"_fc2_w"]
    c = S[head+"_fc2_b"]
    active = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    rows = slice(offset, offset+9)

    # Preserve every potentially nonlinear unit and its outgoing weights.
    n = len(nonlinear)
    slots = slice(cursor, cursor+n)
    Uout[slots] = U[nonlinear]
    bout[slots] = b[nonlinear]
    Vout[rows, slots] = V[:, nonlinear]
    cursor += n

    # The always-active units contribute L*g+d.
    L = V[:, active] @ U[active]
    d = c + V[:, active] @ b[active]
    shift = np.maximum(0.0, -L.min(axis=0))
    shifted = L + shift[None, :]
    assert np.min(shifted) >= 0

    # ReLU((L_i+shift)*g) - ReLU(shift*g) = L_i*g for g >= 0.
    linstart = cursor
    Uout[cursor:cursor+9] = shifted
    Vout[rows, cursor:cursor+9] = np.eye(9)
    cursor += 9
    Uout[cursor] = shift
    Vout[rows, cursor] = -1.0
    cursor += 1
    cout[rows] = d

    reconstructed = Vout[rows, linstart:cursor] @ Uout[linstart:cursor]
    reconstructed32 = (Vout[rows, linstart:cursor].astype(np.float32).astype(np.float64)
                       @ Uout[linstart:cursor].astype(np.float32).astype(np.float64))
    print(head, "preserved nonlinear units", n,
          "affine coefficient residual", np.max(np.abs(reconstructed-L)),
          "float32 coefficient residual", np.max(np.abs(reconstructed32-L)))

answer = dict(fc1_w=Uout, fc1_b=bout, fc2_w=Vout, fc2_b=cout)
assert cursor == 54
for name, array in answer.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all() and np.max(np.abs(array)) <= 1e6
    print(name, array.shape, "maximum magnitude", np.max(np.abs(array)))
np.savez("/work/answer.npz", **answer)
print("Used", cursor, "units; padded", 60-cursor)
