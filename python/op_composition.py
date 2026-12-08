"""Operation composition of each handshake design, per side.

Read directly off src/handshake.c. Counts are (kem_keygen, kem_enc, kem_dec,
sig_sign, sig_verify) for the initiator ("client") and the responder ("server").

check_cert() performs exactly one signature verification, so every certificate
in a flight adds one sig_verify to the side that receives it.

validate() checks these counts against the x86 cycle totals that handshake.c
recorded, which is what justifies using them to substitute measured Cortex-M4
costs in place of the single global kappa.
"""

OPS = ('kem_keygen', 'kem_enc', 'kem_dec', 'sig_sign', 'sig_verify')

#                    initiator                       responder
#          kgen enc dec sign ver        kgen enc dec sign ver
COMP = {
    'KEM-raw':     ((1, 1, 1, 0, 0), (0, 1, 1, 0, 0)),
    'KEM-cert':    ((1, 1, 1, 0, 1), (0, 1, 1, 0, 0)),
    'SIG-raw':     ((1, 0, 1, 0, 1), (0, 1, 0, 1, 0)),
    'SIG-cert':    ((1, 0, 1, 0, 2), (0, 1, 0, 1, 0)),
    'MUT-raw':     ((1, 0, 1, 1, 1), (0, 1, 0, 1, 1)),
    'MUT-cert':    ((1, 0, 1, 1, 2), (0, 1, 0, 1, 2)),
    'RES-PSK':     ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
    'RES-PSK-KEM': ((1, 0, 1, 0, 0), (0, 1, 0, 0, 0)),
}


def cycles(variant, kem, sig, table, side):
    """Total primitive cycles for one side, given {(scheme, op): cycles}."""
    c = COMP[variant][0 if side == 'initiator' else 1]
    n_kgen, n_enc, n_dec, n_sign, n_ver = c
    t = 0.0
    if kem and kem != '-':
        t += n_kgen * table[(kem, 'keygen')]
        t += n_enc * table[(kem, 'encaps')]
        t += n_dec * table[(kem, 'decaps')]
    if sig and sig != '-':
        t += n_sign * table[(sig, 'sign')]
        t += n_ver * table[(sig, 'verify')]
    return t
