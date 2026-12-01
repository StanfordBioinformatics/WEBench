# WHY: Compare the already-built candidates' decisions against the source's
# implied pair decision (pair of the source argmax breed) on the EXECUTE results,
# and check whether candidate A's "partner drag-down" failure mode is systematic.
import numpy as np

src = np.array([
 [ 0.48, -1.52,  0.62,  1.22, -0.83, -0.36,  1.07,  0.35, -1.21, -0.79,
  -1.71,  0.09,  1.57, -0.78,  1.12,  1.99, -0.31, -1.44, -1.17,  1.13],
 [ 1.43,  0.21,  2.33,  1.84,  0.34,  2.07,  1.48, -1.43,  0.61, -1.52,
  -0.98,  1.11,  0.66,  0.13,  0.47,  1.75, -0.55,  0.36, -0.32,  0.83],
 [ 1.77, -0.74,  1.12, -1.98,  0.65,  0.76,  1.87, -0.89,  0.23, -0.12,
   0.82,  1.32, -1.56,  0.21, -1.43,  1.39,  0.27,  0.66,  0.98, -0.41],
 [ 2.98,  0.87, -1.44,  1.09,  1.86,  0.23,  1.12,  1.34, -1.87,  0.66,
  -0.22,  0.71,  0.84,  1.45, -0.98,  2.11,  0.51, -1.02,  0.79,  1.52],
 [ 0.11, -1.87,  1.43,  0.94, -1.21,  0.35,  1.63, -0.44,  1.72,  0.98,
  -0.54,  1.02,  0.91,  1.16, -1.09,  1.87,  1.24,  1.95,  0.63, -0.71]])

A = np.array([
 [ 1.48, -0.14,  0.26,  1.66,  1.27,  3.12,  2.69,  0.69, -1.62,  0.04],
 [ 1.64,  2.09,  4.4,   1.47,  0.57,  2.58,  1.13, -1.26, -1.5,  -0.43],
 [ 1.03,  2.1,  1.88,  1.98,  0.48,  0.98,  0.13,  0.09,  0.85,  0.29],
 [ 4.07,  2.23, -1.21,  1.42,  2.35,  3.63,  1.82,  2.13,  1.25, -0.22],
 [ 0.7,  0.8,  1.78,  2.4,   2.11,  1.58,  0.55,  2.84, -0.11,  1.85]])

B = np.array([
 [ 0.74,  1.07, -0.25,  0.54,  0.9,  2.08,  1.93,  0.43, -0.71,  0.31],
 [ 1.56,  1.48,  2.66,  1.87,  0.85,  2.65,  0.63, -0.85, -0.65, -0.11],
 [ 1.36,  1.98,  1.04,  1.69,  0.57,  1.05,  0.74,  0.31,  1.32,  0.55],
 [ 3.22,  1.98, -0.66,  1.36,  2.03,  3.13,  0.92,  1.94,  0.87, -0.05],
 [ 0.58,  1.84,  1.31,  1.77,  1.44,  1.66,  0.29,  2.15,  0.77,  0.59]])

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
pair_of = np.zeros(20, int)
for c,(a,b) in enumerate(pairs):
    pair_of[a] = c; pair_of[b] = c

src_pair = pair_of[src.argmax(1)]
print("source argmax unit:", src.argmax(1), "-> pair:", src_pair)
print("A argmax:", A.argmax(1), " agree:", A.argmax(1) == src_pair)
print("B argmax:", B.argmax(1), " agree:", B.argmax(1) == src_pair)

# ideal pair score from source logits: max over pair (and logsumexp)
for i in range(5):
    l = src[i]
    mx = np.array([max(l[a],l[b]) for a,b in pairs])
    se = np.array([np.log(np.exp(l[a])+np.exp(l[b])) for a,b in pairs])
    print(f"in {i}: ideal-max pair {mx.argmax()} (logsumexp pair {se.argmax()}), "
          f"A pair {A[i].argmax()}, B pair {B[i].argmax()}")
