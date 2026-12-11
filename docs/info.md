<!---
This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

A tiny **MobileViT** recognises a handwritten digit (0 to 9). You draw the digit on a web page on the PC.
The page sends it over a UART, and the chip shows the answer on the 7-segment display and sends it back
as an ASCII character.

MobileViT mixes a convolution, which sees **local** strokes, with a transformer, which relates the
**global** layout of the patches. This chip keeps one MobileViT block, reduced to fit one tile.

The design uses **approximate computing**, after T. H. Teo, *A Quick Understanding of Artificial Neural
Network in Preparation for Integrated Circuits Design* (SSRN 5384544, 2025): quantised fixed-point
weights, multiplexers in place of multipliers (the paper's `mux_multiplier`), the hard perceptron
`sgn(x)` (eq. 1), and piecewise-linear (PWL) functions in place of nonlinear ones. **The chip contains no
multiplier.**

### The network

The drawing is reduced to 16 × 16 black and white pixels, the same way MNIST digits are prepared, and
cut into 16 patches of 4 × 4 pixels.

| Step | Computation (integers only) | Approximation in hardware |
|---|---|---|
| **Local:** 3 × 3 convolution, 4 channels | conv[k] = bc[k] + Σ_taps (pixel ? Wc[k][tap] : 0) | 1-bit pixel: the multiply is a **multiplexer** |
| Conv activation | a = 1 if conv > 0, else 0 | the paper's hard **perceptron sgn** (eq. 1); its PWL sigmoid ½ + y/8 is the training gradient |
| Pooling 2 × 2 | f = a₀ OR a₁ OR a₂ OR a₃ | max of 1-bit values is an **OR gate** |
| **Unfold:** tokens | each patch → 2 × 2 cells × 4 channels = 16 binary features | |
| Embedding + position, 16 channels | e[t][j] = Σ_f (f[t][f] ? We[j][f] : 0) + R[row][j] + C[col][j] | 1-bit features: **multiplexer** again; 3-bit We, 4-bit R, C |
| Activation | h = 0 (e < 0), e (e < 8), min(15, 8 + (e − 8) >> 2) | **PWL** knee and ceiling (3 segments) |
| **Global:** CLS attention score | sh_t = clamp((u · h_t + su) >> 4, 0, 9), in half steps | u = ±2^k: **shift multiplexer** |
| Value, 8 channels | v[t][i] = clamp((M[i] · h_t + bv[i]) >> 3, −8, 7) | M = ±2^k: shift multiplexer |
| Softmax exponential | w_t = 2^(sh>>1) · (1 + (sh & 1)/2) | **PWL 2^x** (Mitchell): z' = z + (z >> 1), then a shift |
| Classifier | logit[c] = b[c] + Σ_t w_t · (b[c] + G[c] · v_t) | G = ±2^k: shift multiplexer |
| Softmax division | removed: it scales every class alike | argmax only |

The network was trained on MNIST with quantisation-aware training that models every one of these
approximations exactly (`model/train.py`). It recognises **88.0 %** of the 10,000 MNIST test digits after
reduction to 16 × 16 binary. The plain approximate tiny ViT without the convolution reaches 83.5 %. Real
handwriting on the pad may score lower.

### The hardware

- **Streaming convolution, no image memory.** Each token arrives as its 6 × 6 window (the patch and a
  one-pixel border), row by row. When pixel (y + 2, x + 2) arrives, the 3 × 3 neighbourhood of output
  (y, x) sits at fixed places of a 15-bit shift register, so the chip needs no window store and no address
  multiplexer. One adder runs the 4 channels × 9 taps in 36 clocks, well before the next pixel arrives
  (174 clocks later). The sgn results are ORed straight into the token's 16 feature bits.
- **The PC sends the drawing 10 times**, once per class (840 bytes, 146 ms at 57,600 baud). In each pass
  the chip computes the score of one class, so no logits or attention sums are stored.
- **Shift-multiplexer MAC.** Each power-of-two weight is a 4-bit code {sign, e}: a multiplexer picks
  h << (e − 1) and one adder adds or subtracts it, one weight per clock. While it works on channel j, a
  second adder builds h for channel j + 1, one feature per clock, through the PWL activation.
- **PWL softmax.** An odd half-step score costs one shift-add (z + z >> 1). The integer part is a bit
  offset when z' is added into the serial logit.
- **Serial logit.** The logit and the best logit rotate through 19-bit rings, one bit per clock. A 1-bit
  adder and a 1-bit comparator update them.

### UART protocol (8N1, clock / 174: 57,600 baud at 10 MHz)

Each byte's first bit on the line (bit 0) says what kind of byte it is:

- `bit0 = 1`: **pass header**. Bits 4..1 hold the class c (0 to 9).
- `bit0 = 0`: bits 1 to 7 carry **seven pixels**.

One pass is the header followed by 83 pixel bytes. They hold the 16 tokens of 36 pixels (576 bits)
and 5 padding bits. Tokens go row by row through the 4 × 4 patches. A token is the 6 × 6 window from
image row 4·ty − 1 and column 4·tx − 1, row by row, with 0 outside the image. Send passes for classes 0 to
9 in order. After the last pass the chip answers with one character, `'0'` to `'9'`.

### Pins

| Pin | Use |
|---|---|
| ui[3] / uo[4] | UART RX / TX to the RP2040 on the demo board (Tiny Tapeout "UART to USB" pinout). uo[4] is also segment E. It carries TX only while the answer is sent (about 0.2 ms). |
| uio[0..3] | PMOD UART, Tiny Tapeout pinout, top row: CTS (in), TXD (out), RXD (in), RTS (out, high = busy computing) |
| ui[0] | RX source: 0 = ui[3] (USB through the RP2040), 1 = uio[2] (PMOD) |
| ui[1] | 1 = obey CTS on uio[0] (low = go) before sending the answer |
| uo[0..6], uo[7] | 7-segment display; shows `-` while an image comes in. The decimal point toggles on every result. |
| uio[4..7] | The recognised digit in binary |

## How to test

**With the demo board (USB):**

1. Select the project, set the clock to 10 MHz and leave all `ui` inputs at 0. The web page does this for
   you through the bridge.
2. Open `pad/index.html` from the project repository in Chrome or Edge. Choose **Demo board USB** and
   press **Connect chip**, then pick the board's serial port. The page pastes a small MicroPython bridge
   (`pad/tt_bridge.py`) into the RP2040. The bridge forwards the image to the chip's UART on
   ui[3]/uo[4] at 57,600 baud.
3. Draw a digit. The page shows:
   - the 16 × 16 tokens it sent, shaded by the model's attention;
   - the 4 convolution feature maps after OR pooling;
   - the UART bytes;
   - the chip's answer next to its own copy of the model, with all 10 class scores.

   The board's 7-segment display shows the digit.

**With a USB-UART adapter (3.3 V) on the uio PMOD:** set ui[0] = 1 (and ui[1] = 1 if the adapter uses
CTS/RTS). On the page, choose **USB-UART adapter**, 57,600 baud at a 10 MHz clock, and tick **RTS/CTS
flow control** if it is wired.

**From a terminal:** `python3 pad/send_digit.py PORT [--adapter] [--test N]` sends a test digit with
pyserial.

The page also works without a chip. It runs the same bit-exact approximate model, so you can try it
straight away.

At a different clock, the baud rate is clock / 174. For example, 20 MHz gives 115,200 baud.

## External hardware

None with the Tiny Tapeout demo board: the PC talks to the chip through the board's USB port and the
RP2040. You can also use a 3.3 V USB-UART adapter on the uio PMOD (top row), optionally with RTS/CTS
flow control.
