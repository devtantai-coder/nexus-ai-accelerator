#!/usr/bin/env bash
# NEXUS full regression — one command runs every self-test and testbench.
# Usage: bash verification/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PASS=0; FAIL=0; FAILED=()
say()  { printf '%s\n' "$*"; }
ok()   { PASS=$((PASS+1)); say "  [PASS] $1"; }
bad()  { FAIL=$((FAIL+1)); FAILED+=("$1"); say "  [FAIL] $1"; }

run_py() {  # name, cmd...
  local name="$1"; shift
  if "$@" >/tmp/nexus_reg.out 2>&1; then ok "$name"; else bad "$name"; sed 's/^/      /' /tmp/nexus_reg.out | tail -6; fi
}

run_tb() {  # name, out, src...
  local name="$1" out="$2"; shift 2
  if iverilog -g2012 -I verification -I rtl/attention -o "$out" "$@" 2>/tmp/nexus_reg.cc \
     && vvp "$out" >/tmp/nexus_reg.out 2>&1; then
    if grep -qE "FAIL" /tmp/nexus_reg.out; then bad "$name"; grep -E "FAIL" /tmp/nexus_reg.out | sed 's/^/      /';
    else ok "$name ($(grep -oE "ALL[^—]*|PASS" /tmp/nexus_reg.out | head -1))"; fi
  else bad "$name (compile/run)"; sed 's/^/      /' /tmp/nexus_reg.cc /tmp/nexus_reg.out | tail -8; fi
}

say "== vectors =="
for g in gen_fp_vectors gen_fmt_vectors gen_softmax_vectors gen_fp32_vectors gen_epilogue_vectors; do
  run_py "vectors/$g" python3 "verification/vectors/$g.py"
done

say "== python models =="
run_py "T1 roofline"        python3 simulator/t1/nexus_roofline.py
run_py "T2 sim selftest"    python3 simulator/t2/nexus_sim.py --selftest
run_py "T2 power model"     python3 simulator/t2/nexus_power.py
run_py "compiler selftest"  python3 compiler/nexus_graph.py --selftest

say "== end-to-end loop =="
if python3 compiler/nexus_graph.py --emit mlp build/mlp.nxt >/dev/null 2>&1 \
   && python3 simulator/t2/nexus_sim.py --workload run:build/mlp.nxt >/dev/null 2>&1; then
  ok "graph -> NXT1 -> T2 execute"
else bad "graph -> NXT1 -> T2 execute"; fi

say "== rtl testbenches =="
run_tb "te_array (int)"      /tmp/reg_ta  rtl/tensor/te_array.sv verification/tb_te_array.sv
run_tb "te_array (bf16)"     /tmp/reg_taf rtl/tensor/te_bf16_mac.sv rtl/tensor/te_array.sv verification/tb_te_array_fp.sv
run_tb "te_array (fp8)"      /tmp/reg_ta8 rtl/quant/te_fmt_cvt.sv rtl/quant/te_fp8_mac.sv rtl/tensor/te_bf16_mac.sv rtl/tensor/te_array.sv verification/tb_te_array_fp8.sv
run_tb "te_array auto-drain" /tmp/reg_taa rtl/tensor/te_array.sv verification/tb_te_array_auto.sv
run_tb "te_fmt_cvt"          /tmp/reg_fc  rtl/quant/te_fmt_cvt.sv verification/tb_te_fmt_cvt.sv
run_tb "te_fp8_mac"          /tmp/reg_f8m rtl/quant/te_fmt_cvt.sv rtl/quant/te_fp8_mac.sv rtl/tensor/te_bf16_mac.sv verification/tb_fp8_mac.sv
run_tb "te_epilogue"         /tmp/reg_ep  rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv rtl/attention/exp_lut.sv rtl/tensor/te_epilogue.sv verification/tb_te_epilogue.sv
run_tb "te_sparse_skip"       /tmp/reg_ss  rtl/tensor/te_sparse_skip.sv verification/tb_te_sparse_skip.sv
run_tb "td64_walker"         /tmp/reg_wk  rtl/moe/td64_walker.sv verification/tb_td64_walker.sv
run_tb "softmax_online"      /tmp/reg_sm  rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv rtl/attention/exp_lut.sv rtl/attention/softmax_online.sv verification/tb_softmax_online.sv
run_tb "fp32_ops"            /tmp/reg_f32 rtl/vector/fp32_addsub.sv rtl/vector/fp32_mul.sv verification/tb_fp32_ops.sv
run_tb "group_exec (integ.)" /tmp/reg_ge  rtl/moe/td64_walker.sv rtl/tensor/te_array.sv verification/tb_group_exec.sv

say "=================================================="
say "REGRESSION: $PASS passed, $FAIL failed"
if [ "$FAIL" -ne 0 ]; then printf '  failed: %s\n' "${FAILED[@]}"; exit 1; fi
exit 0
