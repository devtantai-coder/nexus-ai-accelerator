"""
NEXUS runtime — NXT1 task binary codec (shared by compiler and simulator).

Format: isa/nexus_isa_v1.md §9 (header), §5 (TD64), §3 (encodings),
§4 (opcode map). v1.0 erratum 1 applied (T-type sub at [31:25]).

Sim conventions documented here (ISA leaves these fields' units open):
  * dma.copy len field [27:20]: 8-bit count of 4 KB units (max 1 MB/copy).
  * OP-Y-GRP (0x60): count[24]==1 -> grp.wait, ==0 -> grp.commit.
  * attn.fwd TD64: M=ctx_q, N=heads_q*d, K=ctx_kv, ld=heads_kv.
  * group lists: group_next==0 ends the chain; index 0 may be a list head
    but never a link target (matches rtl/moe/td64_walker.sv).
"""
import struct

MAGIC = b"NXT1"
ISA_REV = 1

# opcodes (ISA §4)
OP_MMA, OP_MMAG, OP_MMAS, OP_EPI, OP_ACC = 0x20, 0x21, 0x22, 0x23, 0x24
OP_ATTN, OP_ATTN_CFG = 0x30, 0x31
OP_DMA, OP_DMA_KV, OP_DMA_CMP = 0x50, 0x51, 0x52
OP_YGRP, OP_YBAR, OP_YFENCE = 0x60, 0x61, 0x62

OP_NAMES = {OP_MMA: "mma.desc", OP_MMAG: "mma.group", OP_EPI: "epilogue",
            OP_ACC: "acc.op", OP_ATTN: "attn.fwd", OP_DMA: "dma.copy",
            OP_YGRP: "grp", OP_YBAR: "bar", OP_MMAS: "mma.sparse"}

# engine_mask bits (header)
ENG_TE, ENG_DMA, ENG_VEC, ENG_ATTN, ENG_COLL = 1, 2, 4, 8, 16

DMA_UNIT = 4096

# TD64 fmt codes (ISA §5)
FMT_BF16, FMT_FP16, FMT_TF32, FMT_FP32 = 0, 1, 2, 3
FMT_FP8E4M3, FMT_FP8E5M2, FMT_MXFP4, FMT_NVFP4 = 4, 5, 6, 7
FMT_INT8, FMT_INT4, FMT_FP64 = 8, 9, 10


# --------------------------------------------------------------------------
# instruction encoders (64-bit, ISA §3)
# --------------------------------------------------------------------------
def enc_t(op, sub=0, grp=0, td_a=0, td_b=0, acc=0, f32=0):
    """T-type. sub at [31:25] per v1.0 erratum 1."""
    return ((f32 & 0xFFFFFFFF) << 32) | ((sub & 0x7F) << 25) \
        | ((grp & 0xF) << 21) | ((td_a & 0xF) << 17) | ((td_b & 0xF) << 13) \
        | ((acc & 0x3F) << 7) | (op & 0x7F)


def enc_d(op=OP_DMA, sub=0, grp=0, length=0, td=0, src=0, dst=0):
    """D-type. length in 4 KB units."""
    return ((dst & 0xFFFFFF) << 40) | ((src & 0xFF) << 32) \
        | ((td & 0xF) << 28) | ((length & 0xFF) << 20) \
        | ((grp & 0xF) << 21) | ((sub & 0x1F) << 7) | (op & 0x7F)


def enc_y(op=OP_YGRP, grp=0, count=0, bar=0):
    """Y-type. For OP-Y-GRP: count bit0==1 -> grp.wait, ==0 -> grp.commit."""
    return ((count & 0xFFFF) << 24) | ((bar & 0xFFF) << 12) \
        | ((grp & 0x1F) << 7) | (op & 0x7F)


def dis(ins):
    """Minimal disassembler for reports/debug."""
    op = ins & 0x7F
    name = OP_NAMES.get(op, f"op_{op:#04x}")
    if op in (OP_MMA, OP_MMAG, OP_MMAS, OP_EPI, OP_ACC, OP_ATTN):
        return (f"{name} acc={(ins>>7)&0x3F} td_a={(ins>>17)&0xF} "
                f"td_b={(ins>>13)&0xF} grp={(ins>>21)&0xF}")
    if op in (OP_DMA, OP_DMA_KV, OP_DMA_CMP):
        return f"{name} len={(ins>>20)&0xFF}x4K grp={(ins>>21)&0xF}"
    if op == OP_YGRP:
        return f"grp.{'wait' if (ins>>24)&1 else 'commit'} grp={(ins>>7)&0x1F}"
    return name


# --------------------------------------------------------------------------
# TD64 (ISA §5, 64 bytes, little-endian byte order)
# --------------------------------------------------------------------------
def pack_td64(base=0, group_next=0, m=0, n=0, k=0, ld=0,
              fmt_a=FMT_BF16, fmt_b=FMT_BF16, fmt_acc=FMT_FP32,
              scale_mode=0, flags=0, epilogue=0):
    td = bytearray(64)
    td[0:6] = (base & 0xFFFFFFFFFFFF).to_bytes(6, "little")
    td[6:8] = group_next.to_bytes(2, "little")
    td[8:10] = m.to_bytes(2, "little")
    td[10:12] = n.to_bytes(2, "little")
    td[12:14] = k.to_bytes(2, "little")
    td[14:16] = ld.to_bytes(2, "little")
    td[24] = ((fmt_b & 0xF) << 4) | (fmt_a & 0xF)
    td[25] = ((scale_mode & 0xF) << 4) | (fmt_acc & 0xF)
    td[47] = flags & 0xFF
    td[48:50] = epilogue.to_bytes(2, "little")
    return bytes(td)


def unpack_td64(td):
    return {
        "base": int.from_bytes(td[0:6], "little"),
        "group_next": int.from_bytes(td[6:8], "little"),
        "M": int.from_bytes(td[8:10], "little"),
        "N": int.from_bytes(td[10:12], "little"),
        "K": int.from_bytes(td[12:14], "little"),
        "ld": int.from_bytes(td[14:16], "little"),
        "fmt_a": td[24] & 0xF, "fmt_b": td[24] >> 4,
        "fmt_acc": td[25] & 0xF, "scale_mode": td[25] >> 4,
        "flags": td[47],
        "epilogue": int.from_bytes(td[48:50], "little"),
    }


# --------------------------------------------------------------------------
# task binary (ISA §9)
# --------------------------------------------------------------------------
def write_nxt(path, tds, insns, sram_footprint, acc_tiles_mask, engine_mask,
              const=b""):
    """tds: list of 64-byte TD64; insns: list of 64-bit ints.
    Creates parent directories (fresh CI checkout has no build/)."""
    import os
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    entry_pc = 0x40 + 64 * len(tds)
    hdr = bytearray(64)
    hdr[0:4] = MAGIC
    hdr[4:6] = ISA_REV.to_bytes(2, "little")
    hdr[6:8] = (1).to_bytes(2, "little")            # n_task_slots
    hdr[8:12] = sram_footprint.to_bytes(4, "little")
    hdr[12:20] = acc_tiles_mask.to_bytes(8, "little")
    hdr[20:22] = engine_mask.to_bytes(2, "little")
    hdr[22:24] = len(tds).to_bytes(2, "little")
    hdr[24:28] = entry_pc.to_bytes(4, "little")
    hdr[28:32] = len(insns).to_bytes(4, "little")
    hdr[32:36] = len(const).to_bytes(4, "little")
    with open(path, "wb") as f:
        f.write(hdr)
        for td in tds:
            assert len(td) == 64
            f.write(td)
        for ins in insns:
            f.write(int(ins).to_bytes(8, "little"))
        f.write(const)
    return path


def load_nxt(path):
    blob = open(path, "rb").read()
    if blob[0:4] != MAGIC:
        raise ValueError(f"{path}: bad magic {blob[0:4]!r}")
    isa_rev, slots = struct.unpack_from("<HH", blob, 4)
    sram, = struct.unpack_from("<I", blob, 8)
    acc_mask, = struct.unpack_from("<Q", blob, 12)
    eng_mask, td_count = struct.unpack_from("<HH", blob, 20)
    entry_pc, n_insns, n_const = struct.unpack_from("<III", blob, 24)
    tds = [unpack_td64(blob[0x40 + 64 * i: 0x40 + 64 * i + 64])
           for i in range(td_count)]
    insns = [int.from_bytes(blob[entry_pc + 8 * i: entry_pc + 8 * i + 8],
                            "little") for i in range(n_insns)]
    const = blob[entry_pc + 8 * n_insns: entry_pc + 8 * n_insns + n_const]
    return {"isa_rev": isa_rev, "sram": sram, "acc_mask": acc_mask,
            "eng_mask": eng_mask, "tds": tds, "insns": insns, "const": const}
