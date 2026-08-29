"""Shared exact-arithmetic golden functions for NEXUS FP8/BF16 datapaths.

Single source of truth for the composed FP8 MAC golden. Both
gen_fp8_mac_vectors.py and gen_fp8_array_vectors.py import from here so the
PE-level and array-level FP8 tests can never drift apart.

Stage 1 (fmt_golden): exact FP8 -> BF16 with E8M0 block scale — mirror of
rtl/quant/te_fmt_cvt.sv (proven 708/708 bit-exact).
Stage 2 (mac_golden): BF16 x BF16 + FP32 -> FP32, exact product + single
RN-even rounding + full special-value semantics — mirror of
rtl/tensor/te_bf16_mac.sv (proven 16/16 bit-exact).
"""
from fractions import Fraction

QNAN = 0x7FC00000


# ----------------------------------------------------------------------
# Stage 1: FP8 -> BF16 with E8M0 scale
# ----------------------------------------------------------------------
def e4m3_value(code):
    s = code >> 7
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 0 and m == 0:
        return ("zero", s)
    if e == 0xF and m == 0x7:
        return ("nan", s)
    if e == 0:
        return (s, Fraction(m, 512))                 # m * 2^-9
    return (s, Fraction(8 + m, 8) * Fraction(2) ** (e - 7))


def e5m2_value(code):
    s = code >> 7
    e = (code >> 2) & 0x1F
    m = code & 0x3
    if e == 0 and m == 0:
        return ("zero", s)
    if e == 0x1F:
        return ("inf", s) if m == 0 else ("nan", s)
    if e == 0:
        return (s, Fraction(m, 65536))               # m * 2^-16
    return (s, Fraction(4 + m, 4) * Fraction(2) ** (e - 15))


def bf16_of(sign, value, scale_pow2):
    fr = value * Fraction(2) ** scale_pow2
    if fr == 0:
        return sign << 15
    afr = abs(fr)
    e = afr.numerator.bit_length() - afr.denominator.bit_length()
    while Fraction(2) ** (e + 1) <= afr:
        e += 1
    while Fraction(2) ** e > afr:
        e -= 1
    biased = e + 127
    if biased >= 255:
        return (sign << 15) | 0x7F80                 # scale overflow -> inf
    if biased <= 0:
        return sign << 15                            # underflow flush (v0)
    scaled = afr / Fraction(2) ** e                  # in [1,2)
    frac7 = int((scaled - 1) * 128)
    assert 0 <= frac7 < 128
    return (sign << 15) | (biased << 7) | frac7


def fmt_golden(code, mode, scale_e8m0):
    val = e5m2_value(code) if mode else e4m3_value(code)
    if val[0] == "nan":
        return (val[1] << 15) | 0x7F80 | 0x40
    if val[0] == "zero":
        return val[1] << 15
    if val[0] == "inf":
        return (val[1] << 15) | 0x7F80
    s, v = val
    return bf16_of(s, v, scale_e8m0 - 127)


# ----------------------------------------------------------------------
# Stage 2: BF16 x BF16 + FP32 -> FP32
# ----------------------------------------------------------------------
def bf16_unpack(bits):
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    if e == 0:
        return ("zero", s, 0, 0)
    if e == 0xFF:
        return ("inf" if m == 0 else "nan", s, 0, 0)
    return ("norm", s, 0x80 | m, e - 127 - 7)


def fp32_unpack(bits):
    s = bits >> 31
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    if e == 0:
        return ("zero", s, 0, 0)
    if e == 0xFF:
        return ("inf" if m == 0 else "nan", s, 0, 0)
    return ("norm", s, (1 << 23) | m, e - 127 - 23)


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


def round_fp32(v):
    if v is None:
        return 0
    s, mag, p = v
    msb = mag.bit_length() - 1
    biased = p + msb + 127
    if biased >= 255:
        return (s << 31) | 0x7F800000
    if biased <= 0:
        return s << 31
    if msb >= 23:
        shift = msb - 23
        kept = mag >> shift
        if shift > 0:
            dropped = mag & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            if dropped > half or (dropped == half and (kept & 1)):
                kept += 1
                if kept == (1 << 24):
                    kept = 1 << 23
                    biased += 1
                    if biased >= 255:
                        return (s << 31) | 0x7F800000
        return (s << 31) | (biased << 23) | (kept & 0x7FFFFF)
    return (s << 31) | (biased << 23) | ((mag << (23 - msb)) & 0x7FFFFF)


def mac_golden(a_bf, b_bf, acc_bits):
    A = bf16_unpack(a_bf)
    B = bf16_unpack(b_bf)
    C = fp32_unpack(acc_bits)
    a_nan, b_nan, acc_nan = A[0] == "nan", B[0] == "nan", C[0] == "nan"
    a_inf, b_inf, acc_inf = A[0] == "inf", B[0] == "inf", C[0] == "inf"
    a_zero, b_zero = A[0] == "zero", B[0] == "zero"
    acc_zero = C[0] == "zero"
    p_sign = A[1] ^ B[1]
    if a_nan or b_nan or acc_nan:
        return QNAN
    if a_inf or b_inf:
        if (a_inf and b_zero) or (b_inf and a_zero):
            return QNAN                              # inf * 0
        if acc_inf and C[1] != p_sign:
            return QNAN                              # inf - inf
        if acc_inf:
            return acc_bits                          # inf + finite
        return (p_sign << 31) | 0x7F800000           # inf product
    if acc_inf:
        return acc_bits
    if a_zero or b_zero:
        return (C[1] << 31) if acc_zero else acc_bits
    prod = (p_sign, A[2] * B[2], A[3] + B[3])
    if acc_zero:
        return round_fp32(prod)                      # exact product
    return round_fp32(add_exact((C[1], C[2], C[3]), prod))


def fp8_mac_golden(a, b, mode, scale_a, scale_b, acc):
    """Composed FP8 MAC golden (PE-level)."""
    return mac_golden(fmt_golden(a, mode, scale_a),
                      fmt_golden(b, mode, scale_b), acc)
