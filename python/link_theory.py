"""link_theory.py - exact analysis of the handshake delivery process.

The Monte-Carlo in link_model.py can be solved in closed form. The reason is a
property of the channel it simulates rather than any approximation: the
Gilbert-Elliott good state is lossless, so a frame can only be lost while the
chain is in the bad state, and the chain is therefore known to be in the bad
state immediately after every loss. Every retry, and every application-layer
retransmission, begins from a known state, so the recursion that would
otherwise need the whole history collapses into two terms.

Computed exactly, for one handshake over one link at one loss rate:

    P(handshake completes)
    E(transmissions per fragment), per fragment
    E(airtime)

and compared against the simulated values in results/link_results.csv.

Notation follows the paper: states (G, B); q_s is the probability an attempt
begun in state s is lost; S is the per-fragment transfer operator; R is the
link-layer retry limit; A is the application-layer retransmission limit.
"""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R_DIR = os.path.join(HERE, '..', 'results')

import link_model as LM
import theory as TH


# --------------------------------------------------------------------------
# per-fragment operator
# --------------------------------------------------------------------------
def fragment_operator(avg_loss, retries, burst):
    """(S, f, E) for one fragment. See theory.ge_matrices for the derivation.

    burst=False is the independent-loss channel the simulation uses as its
    control: every attempt is lost with the same probability, so the chain has a
    single state and the operator is 1x1 lifted to 2x2 for uniformity.
    """
    if not burst or avg_loss == 0:
        p = avg_loss
        f = p ** (retries + 1)
        e = sum(p ** k for k in range(retries + 1))      # 1 + p + ... + p^R
        S = np.array([[1 - f, 0.0], [1 - f, 0.0]])
        return S, np.array([f, f]), np.array([e, e])
    return TH.ge_matrices(avg_loss, retries)


def flight_operator(n_frag, S):
    """S^n: P(flight delivered, chain left in s' | entered in s)."""
    return np.linalg.matrix_power(S, n_frag)


def per_fragment_attempts(n_frag, S, E):
    """E[attempts on fragment i | flight entered in state s], i = 1..n.

    Fragment i is only attempted if fragments 1..i-1 were delivered, so its
    entry distribution is row s of S^(i-1) and the expectation is that row
    applied to E. The result is sub-stochastic on purpose: it already carries
    the probability that the flight reached fragment i at all.
    """
    out = []
    acc = np.eye(2)
    for _ in range(n_frag):
        out.append(acc @ E)
        acc = acc @ S
    return out


def round_airtime(n_frag, S, E, frame_times):
    """a_s: E[airtime of one transmission round | entered in state s].

    A round stops at the first fragment the link layer gives up on, so fragment
    i contributes only in proportion to the probability that the round is still
    alive when it is reached.
    """
    pfa = per_fragment_attempts(n_frag, S, E)
    return np.array([sum(pfa[i][s] * frame_times[i] for i in range(n_frag))
                     for s in (0, 1)])


def flight_delivery(n_frag, S, E, frame_times, app_retx):
    """Exact (p_ok, unnormalised exit distribution, E[airtime], u) for one flight.

    A failed round is resent from its first fragment. Because a loss leaves the
    chain in the bad state, every round after the first begins in B, so the
    whole process is a two-term recursion: one round from the entry state, then
    at most `app_retx` identical rounds from B.

        P(ok | s)  = u_s + (1 - u_s) * sum_{k=1..A} (1 - u_B)^(k-1) * u_B
        E[air | s] = a_s + (1 - u_s) * sum_{k=1..A} (1 - u_B)^(k-1) * a_B

    with u_x = (S^n 1)_x the single-round delivery probability and a_x the
    truncation-aware airtime of one round from x.
    """
    M = flight_operator(n_frag, S)
    u = M @ np.ones(2)
    a = round_airtime(n_frag, S, E, frame_times)

    p_ok = np.zeros(2)
    air = np.zeros(2)
    exit_unnorm = np.zeros((2, 2))
    for s in (0, 1):
        p_ok[s] = u[s]
        air[s] = a[s]
        exit_unnorm[s] = M[s].copy()
        w = 1.0 - u[s]
        for _ in range(app_retx):
            p_ok[s] += w * u[1]
            air[s] += w * a[1]
            exit_unnorm[s] += w * M[1]
            w *= (1.0 - u[1])
    return p_ok, exit_unnorm, air, u


def handshake_analysis(link_name, flight_sizes, compute_s, avg_loss, burst):
    """Exact success probability and expected airtime for one handshake.

    Flights are sent in order and the chain carries across them, so the entry
    distribution of flight j is the exit distribution of flight j-1. The chain
    starts in the good state, as the simulation's Chan does, and the handshake
    is abandoned at the first flight that exhausts its retransmissions, so a
    flight's airtime is only incurred if every earlier flight arrived.
    """
    L = LM.LINKS[link_name]
    S, f, E = fragment_operator(avg_loss, L['link_retries'], burst)
    app_retx = L['app_retx']

    state = np.array([1.0, 0.0])
    p_reach = 1.0
    air = 0.0
    frames_total = 0
    per_flight = []          # expected airtime attributable to each flight
    for sz in flight_sizes:
        fr = L['frames'](sz)
        ft = [L['t'](b) for b in fr]
        n = len(fr)
        frames_total += n
        p_ok, exit_unnorm, fair, u = flight_delivery(n, S, E, ft, app_retx)
        this = p_reach * float(fair @ state)
        air += this
        per_flight.append(this)
        p_flight = float(p_ok @ state)
        nxt = state @ exit_unnorm
        state = nxt / nxt.sum() if nxt.sum() > 0 else np.array([0.0, 1.0])
        p_reach *= p_flight
    return dict(success=p_reach, airtime=air, frames=frames_total,
                per_flight=per_flight,
                compute=sum(compute_s), latency_lower=air + sum(compute_s))


# --------------------------------------------------------------------------
# validation against the Monte-Carlo
# --------------------------------------------------------------------------
def validate():
    import pandas as pd
    hs = pd.read_csv(f'{R_DIR}/handshake.csv')
    sim = pd.read_csv(f'{R_DIR}/link_results.csv')
    sim = sim[~sim.selective]           # non-selective is what the analysis covers

    rows = []
    for _, s in sim.iterrows():
        h = hs[(hs.variant == s.variant) & (hs.kem == s.kem) & (hs.sig == s.sig)]
        if h.empty:
            continue
        h = h.iloc[0]
        flights = [m for m in (h.msg1, h.msg2, h.msg3, h.msg4) if m > 0]
        a = handshake_analysis(s.link, flights, [0.0] * len(flights), s.loss, bool(s.burst))
        rows.append(dict(variant=s.variant, kem=s.kem, sig=s.sig, link=s.link,
                         loss=s.loss, burst=bool(s.burst), device=s.device,
                         sim_success=s.success, th_success=a['success'],
                         sim_air=s.airtime_mean, th_air=a['airtime'], runs=s.runs))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import pandas as pd
    pd.set_option('display.width', 200)

    df = validate()
    df['air_err'] = (df.th_air - df.sim_air) / df.sim_air * 100
    df['succ_err'] = df.th_success - df.sim_success

    print('=' * 78)
    print(f'analysis vs Monte-Carlo, {len(df)} configurations (non-selective)')
    print('=' * 78)
    print()
    print('airtime, relative error of the analysis (%)')
    print(df.groupby(['link'])['air_err'].describe()[['count', 'mean', '50%', 'min', 'max']].round(3))
    print()
    print('success probability, absolute error')
    print(df.groupby(['link', 'loss'])['succ_err'].describe()[['count', 'mean', '50%', 'min', 'max']].round(5))
    print()
    print('by replication count:')
    print(df.groupby('runs')['air_err'].apply(lambda x: x.abs().mean()).round(3).to_string())
    print()
    print('lossless rows only (should be exact):')
    d0 = df[df.loss == 0]
    print(f'  n = {len(d0)}   max |air err| = {d0.air_err.abs().max():.6f}%   '
          f'max |succ err| = {d0.succ_err.abs().max():.2e}')
    df.to_csv(f'{R_DIR}/analysis_vs_sim.csv', index=False)
    print()
    print('written: results/analysis_vs_sim.csv')
