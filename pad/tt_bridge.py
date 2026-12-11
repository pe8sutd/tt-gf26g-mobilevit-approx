# MicroPython for the RP2040 on the Tiny Tapeout demo board: USB serial <-> chip UART.
# ui[3] = RX of the chip (RP2040 GPIO12 = UART0 TX), uo[4] = TX of the chip (GPIO13 = UART0 RX).
# The chip runs at 10 MHz, so its UART is 57600 baud (clock / 174).
#
# The web page (pad/index.html) and pad/send_digit.py paste this file into the
# board's REPL themselves.  To run it by hand:  mpremote run pad/tt_bridge.py
#
# PC -> board:  "V" + 256 characters 0/1 (16 rows of 16 pixels, 1 = ink) + newline
# board -> PC:  "DIGIT n", or "VIT ERROR ..." lines
import sys, time
from machine import UART, Pin

try:
    from ttboard.demoboard import DemoBoard
    from ttboard.mode import RPMode
    tt = DemoBoard.get()
    tt.shuttle.tt_um_pe8sutd_mobilevit_approx.enable()
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.ui_in.value = 0x08            # ui[3] idle high; ui[0] = 0: RX on ui[3]; clk / 174 = 57600 baud
    tt.clock_project_PWM(10_000_000)
    tt.reset_project(True)
    time.sleep_ms(10)
    tt.reset_project(False)
except Exception as e:
    print("VIT ERROR setup:", e)

uart = UART(0, baudrate=57600, tx=Pin(12), rx=Pin(13), timeout=10)


def frame(bits):
    """Ten passes (class 0..9): header 1 | class << 1, then 83 bytes of 7 pixels << 1.
    Each token is the 6x6 window around a 4x4 patch (zero outside the image), row by row."""
    px = []
    for t in range(16):
        ty, tx = t // 4, t % 4
        for wy in range(6):
            for wx in range(6):
                r, c = 4 * ty - 1 + wy, 4 * tx - 1 + wx
                px.append(1 if 0 <= r < 16 and 0 <= c < 16 and bits[16 * r + c] == "1" else 0)
    px += [0] * 5
    body = bytearray()
    for n in range(0, 581, 7):
        v = 0
        for m in range(7):
            v |= px[n + m] << (m + 1)
        body.append(v)
    out = bytearray()
    for c in range(10):
        out.append(1 | c << 1)
        out.extend(body)
    return out


print("VIT READY")
while True:
    line = sys.stdin.readline().strip()
    if not line.startswith("V") or len(line) != 257:
        continue
    while uart.any():
        uart.read()
    uart.write(frame(line[1:]))      # 840 bytes: about 146 ms at 57600 baud
    t0 = time.ticks_ms()
    ans = None
    while ans is None and time.ticks_diff(time.ticks_ms(), t0) < 2000:
        b = uart.read(1)
        # uo[4] is also display segment E: ignore the noise it makes between answers
        if b and 0x30 <= b[0] <= 0x39:
            ans = b[0] - 0x30
    print("DIGIT %d" % ans if ans is not None else "VIT ERROR no answer from the chip")
