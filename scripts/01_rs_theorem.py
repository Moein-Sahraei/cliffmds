"""Theorem 1: in the frame X Z^{t^m}, dominant errors of [[q, q-2m, m+1]]_q see RS_k."""
from cliffmds import PolyCode, check_rs_structure

print(f"{'code':>16} | kernel = RS_k | no stabilizer | every 2m cols indep. | min weight (pred.)")
for q in (5, 7, 11, 13):
    for m in range(1, (q - 1) // 2 + 1):
        r = check_rs_structure(PolyCode(q, m))
        mw = "-" if r["min_weight"] is None else r["min_weight"]
        print(f"{f'[[{q},{q-2*m},{m+1}]]_{q}':>16} | {str(r['kernel_is_RS']):>12} | {str(r['no_stabilizer']):>13} |"
              f" {str(r['every_2m_independent']):>20} | {mw} ({r['predicted']})")
