#!/usr/bin/env python3
"""
Generate BF16 GEMM test vectors + bit-exact FP32 golden results for
verification/tb_te_array_fp.sv.

Golden model: EXACT integer arithmetic (Python big ints) for every
accumulate step, then a single IEEE-754 binary32 round-to-nearest-even
per step — mathematically identical to the te_bf16_mac scheme (exact
BF16xBF16 product + one FP32 rounding). Mirrors the RTL v0 flush rules:
denormal inputs N/A by construction, subnormal outputs flush to signed
zero, overflow saturates to inf.

Usage:  python3 verification/vectors/gen_fp_vectors.py
Output: verification/vectors/fp_vectors.vh  (deterministic, seed=1234)
"""
import os
import random

SEED = 1234
N = 4          # array dimension under test
K = 32         # K steps
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp_vectors.vh")


# ----------------------------------------------------------------------
# Exact value representation: (sign, mant:int, pos:int)  -> s*m*2^pos
# ----------------------------------------------------------------------
def bf16_exact(bits: int):
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    if e == 0:
        return None                      # zero / flushed denormal
    if e == 0xFF:
        raise ValueError("inf/nan not generated")
    return (s, 0x80 | m, e - 127 - 7)


def fp32_exact(bits: int):
    s = bits >> 31
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    if e == 0:
        return None                      # zero / flushed denormal
    if e == 0xFF:
        raise ValueError("inf/nan not expected in golden acc")
    return (s, (1 << 23) | m, e - 127 - 23)


def add_exact(x, y):
    if x is None:
        return y
    if y is None:
        return x
    sx, mx, px = x
    sy, my, py = y
    p = min(px, py)
    total = ((mx if sx == 0 else -mx) << (px - p)) \
          + ((my if sy == 0 else -my) << (py - p))
    if total == 0:
        return None
    return (1 if total < 0 else 0, abs(total), p)


def round_fp32(v) -> int:
    """Round exact value to binary32, RN-even, with v0 flush rules."""
    if v is None:
        return 0
    s, mag, p = v
    msb = mag.bit_length() - 1
    e_unbiased = p + msb
    biased = e_unbiased + 127
    if biased >= 255:
        return (s << 31) | 0x7F800000            # overflow -> inf
    if biased <= 0:
        return s << 31                           # underflow flush (v0)
    if msb >= 23:
        shift = msb - 23
        kept = mag >> shift
        if shift > 0:
            dropped = mag & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            if dropped > half or (dropped == half and (kept & 1)):
                kept += 1
                if kept == (1 << 24):                # rounding carry
                    kept = 1 << 23
                    biased += 1
                    if biased >= 255:
                        return (s << 31) | 0x7F800000
        return (s << 31) | (biased << 23) | (kept & 0x7FFFFF)
    else:
        kept = mag << (23 - msb)                 # exact, no rounding
        return (s << 31) | (biased << 23) | (kept & 0x7FFFFF)


def bf16_bits(sign: int, exp: int, mant7: int) -> int:
    return ((sign & 1) << 15) | ((exp & 0xFF) << 7) | (mant7 & 0x7F)


def fp32_to_bf16_rn(x: float) -> int:
    """Reference float -> BF16 (for building special values)."""
    import struct
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    # round-to-nearest-even on the low 16 bits
    lsb = (b >> 16) & 1
    rounded = b + 0x7FFF + lsb
    return (rounded >> 16) & 0xFFFF


# ----------------------------------------------------------------------
# Generate operands
# ----------------------------------------------------------------------
rng = random.Random(SEED)

A = [[0] * K for _ in range(N)]      # A[i][k]: N rows x K cols
B = [[0] * N for _ in range(K)]      # B[k][j]: K rows x N cols

for i in range(N):
    for k in range(K):
        A[i][k] = bf16_bits(rng.getrandbits(1), rng.randint(117, 137),
                            rng.getrandbits(7))
for k in range(K):
    for j in range(N):
        B[k][j] = bf16_bits(rng.getrandbits(1), rng.randint(117, 137),
                            rng.getrandbits(7))

# --- directed cases -----------------------------------------------------
# row 1: identical exponents (exact alignment, no shift)
for k in range(K):
    A[1][k] = bf16_bits(rng.getrandbits(1), 127, rng.getrandbits(7))
    B[k][1] = bf16_bits(rng.getrandbits(1), 127, rng.getrandbits(7))

# zero operands
A[2][5] = 0x0000
B[9][0] = 0x0000

# exact cancellation on PE(3,3): products k=0 and k=1 are equal & opposite
v = bf16_bits(0, 130, 0x55)
A[3][0] = v
B[0][3] = v
A[3][1] = v
B[1][3] = bf16_bits(1, 130, 0x55)          # -v

# wide exponent gap (alignment shift > 24 inside one accumulation)
A[0][10] = bf16_bits(0, 150, 0x7F)
B[10][0] = bf16_bits(0, 150, 0x7F)         # product ~ 2^46
A[0][11] = bf16_bits(0, 110, 0x01)
B[11][0] = bf16_bits(0, 110, 0x01)         # product ~ 2^-34

# ----------------------------------------------------------------------
# Golden: per-PE sequential accumulation, exact + single rounding/step
# ----------------------------------------------------------------------
G = [[0] * N for _ in range(N)]
for i in range(N):
    for j in range(N):
        acc_bits = 0                          # +0 as FP32 bits
        for k in range(K):
            # RTL rounds the accumulator to FP32 EVERY cycle, so the golden
            # must parse the rounded acc back and round again per step.
            acc_ex = fp32_exact(acc_bits)
            ea, eb = bf16_exact(A[i][k]), bf16_exact(B[k][j])
            if ea is None or eb is None:
                prod = None                   # product = 0, acc unchanged
            else:
                prod = (ea[0] ^ eb[0], ea[1] * eb[1], ea[2] + eb[2])
            acc_bits = round_fp32(add_exact(acc_ex, prod))
        G[i][j] = acc_bits

# ----------------------------------------------------------------------
# Emit .vh
# ----------------------------------------------------------------------
with open(OUT, "w") as f:
    f.write("// AUTO-GENERATED by gen_fp_vectors.py (seed=%d) — do not edit\n" % SEED)
    f.write("// BF16 GEMM vectors + bit-exact FP32 golden for tb_te_array_fp\n")
    f.write("localparam int VN = %d;\n" % N)
    f.write("localparam int VK = %d;\n\n" % K)
    f.write("reg [15:0] vecA [0:VN-1][0:VK-1];\n")
    f.write("reg [15:0] vecB [0:VK-1][0:VN-1];\n")
    f.write("reg [31:0] vecG [0:VN-1][0:VN-1];\n\n")
    f.write("initial begin\n")
    for i in range(N):
        for k in range(K):
            f.write("    vecA[%d][%d] = 16'h%04X;\n" % (i, k, A[i][k]))
    for k in range(K):
        for j in range(N):
            f.write("    vecB[%d][%d] = 16'h%04X;\n" % (k, j, B[k][j]))
    for i in range(N):
        for j in range(N):
            f.write("    vecG[%d][%d] = 32'h%08X;\n" % (i, j, G[i][j]))
    f.write("end\n")

print(f"wrote {OUT}: N={N} K={K}, {N*K*2} operands, {N*N} golden results")
nz = sum(1 for row in G for v in row if v != 0)
print(f"golden: {nz}/{N*N} non-zero; sample G[0][0]=0x{G[0][0]:08X} "
      f"G[3][3]=0x{G[3][3]:08X}")
