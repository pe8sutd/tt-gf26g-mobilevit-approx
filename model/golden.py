"""Bit-exact reference model of the approximate tiny MobileViT chip (integer arithmetic only).

MobileViT block, reduced to one Tiny Tapeout tile:
  local representation
  * 3x3 convolution, NC = 4 channels, on the 1-bit image (zero padding).  pixel x weight is a
    multiplexer (pixel ? Wc : 0), as Teo's mux_multiplier.
  * activation: the hard perceptron of Teo's paper (eq. 1): a = 1 if conv + bc > 0 else 0
  * 2x2 max-pool of 1-bit features: an OR gate
  unfold
  * each 4x4 patch -> 2x2 pooled cells x 4 channels = 16 binary features = one token
    (feature f = ch * 4 + qy * 2 + qx)
  global representation (transformer)
  * patch embedding: 1-bit features, so feature x weight is again a multiplexer
  * PWL activation: h = 0 (e < 0), e (e < HK), min(HMAX, HK + (e - HK) >> 2)
  * u, M, G are signed powers of two (or 0): each product is a shift picked by a multiplexer
  * attention read out by the CLS query; PWL softmax exponential: score in half steps sh = 0..9,
    weight 2^(sh >> 1) * (1 + (sh & 1) / 2), applied as z' = z + (z >> 1) when sh is odd, then
    shifted left by sh >> 1; no softmax division (argmax is unchanged)
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WIN = 36            # pixels per token on the UART: the 6x6 window (patch + 1-pixel halo)
NBYTES = 83         # pixel bytes per pass: 16 x 36 = 576 bits, 7 per byte (5 padding bits)


def load(path=os.path.join(HERE, 'weights.json')):
    q = json.load(open(path))
    return {k: (np.array(v, dtype=np.int64) if isinstance(v, list) else v) for k, v in q.items()}


def windows(img):
    """16x16 0/1 image -> (16 tokens, 36 pixels): the 6x6 window of each 4x4 patch, row by row."""
    p = np.zeros((18, 18), dtype=np.int64)
    p[1:17, 1:17] = np.asarray(img, dtype=np.int64)
    return np.array([p[4 * (t >> 2):4 * (t >> 2) + 6, 4 * (t & 3):4 * (t & 3) + 6].reshape(-1) for t in range(16)])


def local(img, q):
    """Conv 3x3 (mux-add) -> sgn perceptron -> 2x2 OR pool -> (16 tokens, 16 features)."""
    W = windows(img)
    Wc, bc = q['Wc'], q['bc']
    nc = len(bc)
    feat = np.zeros((16, 4 * nc), dtype=np.int64)
    for t in range(16):
        w = W[t].reshape(6, 6)
        for k in range(nc):
            for oy in range(4):
                for ox in range(4):
                    acc = bc[k] + sum(Wc[k][3 * dy + dx] for dy in range(3) for dx in range(3) if w[oy + dy, ox + dx])
                    if acc > 0:
                        feat[t, 4 * k + 2 * (oy >> 1) + (ox >> 1)] = 1
    return feat


def pwl_act(e, hk, hmax):
    return np.where(e < 0, 0, np.where(e < hk, e, np.minimum(hmax, hk + ((e - hk) >> 2))))


def forward(img, q):
    p = local(img, q)
    pos = (q['R'][:, None, :] + q['C'][None, :, :]).reshape(16, -1)  # [t][j]
    e = p @ q['We'].T + pos                                           # mux-add embedding
    h = pwl_act(e, q['HK'], q['HMAX'])
    sh = np.clip((h @ q['u'] + q['su']) >> q['SS'], 0, 9)             # score, half steps
    v = np.clip((h @ q['M'].T + q['bv']) >> q['VS'], -8, 7)           # [t][i]
    z = v @ q['G'].T + q['b'][None, :]                                # [t][c]
    z = np.where((sh & 1)[:, None] == 1, z + (z >> 1), z)            # PWL 2^x: x1.5 on odd half steps
    logits = q['b'] + (z << (sh >> 1)[:, None]).sum(0)
    return dict(feat=p, e=e, h=h, s=sh, v=v, z=z, logits=logits, digit=int(np.argmax(logits)))


def encode_pass(img, cls):
    """One pass: header (bit0 = 1, bits 4..1 = class) + 83 bytes of 7 pixels (bit0 = 0)."""
    bits = list(windows(img).reshape(-1)) + [0] * (7 * NBYTES - 16 * WIN)
    out = [1 | (cls << 1)]
    for n in range(0, 7 * NBYTES, 7):
        b = 0
        for m in range(7):
            b |= int(bits[n + m]) << (m + 1)
        out.append(b)
    return bytes(out)


def encode_image(img):
    return b''.join(encode_pass(img, c) for c in range(10))


if __name__ == '__main__':
    import gzip, sys
    D = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/data'
    x = np.frombuffer(gzip.open(os.path.join(D, 't10k-images-idx3-ubyte.gz')).read(), np.uint8, offset=16).reshape(-1, 28, 28) / 255
    y = np.frombuffer(gzip.open(os.path.join(D, 't10k-labels-idx1-ubyte.gz')).read(), np.uint8, offset=8)
    lo = lambda i: (i * 28) // 16; hi = lambda i: -((-(i + 1) * 28) // 16)
    q = load(); n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; ok = 0
    for i in range(n):
        b = (np.array([[x[i][lo(r):hi(r), lo(c):hi(c)].mean() for c in range(16)] for r in range(16)]) > 0.35).astype(int)
        ok += forward(b, q)['digit'] == y[i]
    print(f'golden accuracy {ok}/{n} = {ok / n:.4f}')
