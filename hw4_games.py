"""
ECE 627/527 Homework 4 - Game-theoretic formulations of Project 3
(Predictive LEO routing, Group 9).

Reduced instance: 5 London-bound flow groups compete for the 4 ingress ISLs
of the satellite that serves the London gateway in the 6x8, 1000 km
constellation. One decision interval (Delta = 10 s) of the fluid model.

Game 1: static non-cooperative game, complete information -> pure Nash equilibria.
Game 2: static Bayesian game (private demand type, unobserved state of the
        cross-plane link E)                               -> pure Bayes-Nash equilibria.

Run: python3 hw4_games.py
"""
import itertools, json
import numpy as np

# ---------------- network parameters (from the project report) ----------------
C   = 1000.0          # ISL capacity, Mbps
B   = 50.0            # output buffer, Mb
DT  = 10.0            # routing decision interval, s
T_MAX = 150.0         # delay bound in the reward, ms
W_D, W_L, W_R = 0.3, 0.6, 0.1   # reward weights, w_d + w_L + w_r = 1 (assumed)

D_INTRA, D_CROSS, D_GSL = 18.8, 8.0, 4.0   # ms per hop (see report section)

LINKS = ["N", "S", "E", "W"]                     # ingress ISLs of the London satellite
BG    = {"N": 300.0, "S": 200.0, "E": 100.0, "W": 300.0}   # background load, Mbps
R_LO, R_HI = 400.0, 700.0                         # demand types, Mbps

# candidate paths per player: (ingress link, intra hops, cross hops)
PATHS = [
    [("N", 1, 0), ("E", 1, 2), ("W", 1, 2)],   # P1 same plane, 1 north
    [("S", 2, 0), ("E", 2, 2), ("W", 2, 2)],   # P2 same plane, 2 south
    [("E", 1, 1), ("N", 1, 1), ("S", 3, 1)],   # P3 east plane, 1 north
    [("W", 1, 1), ("S", 1, 1), ("N", 3, 1)],   # P4 west plane, 1 south
    [("E", 2, 1), ("S", 2, 1), ("N", 4, 1)],   # P5 east plane, 2 south
]
NP, NK = len(PATHS), 3
K0 = [0] * NP                     # current path = shortest path (index 0)
PROP = np.array([[D_INTRA * a + D_CROSS * b + D_GSL for (_, a, b) in P] for P in PATHS])
LINK = [[l for (l, _, _) in P] for P in PATHS]


def link_state(load):
    """Fluid queue over one interval with empty initial queue.
    Returns (loss fraction, mean queueing delay in ms)."""
    ex = load - C
    if ex <= 0:
        return 0.0, 0.0
    dropped = max(0.0, ex * DT - B)
    loss = dropped / (load * DT)
    if ex * DT <= B:
        qbar = ex * DT / 2
    else:
        tf = B / ex
        qbar = B * (1 - tf / (2 * DT))
    return loss, 1000.0 * qbar / C


def payoffs(a, r, e_up=True):
    """a: path index per player, r: rate per player, e_up: state of link E.
    Returns the reward r_f of the project for each player."""
    load = dict(BG)
    for i in range(NP):
        l = LINK[i][a[i]]
        if l == "E" and not e_up:
            continue                       # traffic on a broken link never arrives
        load[l] += r[i]
    st = {l: link_state(load[l]) for l in LINKS}
    u = np.zeros(NP)
    for i in range(NP):
        l = LINK[i][a[i]]
        if l == "E" and not e_up:
            u[i] = 0.0                     # path down -> reward 0 (project rule)
            continue
        loss, dq = st[l]
        D = min(PROP[i, a[i]] + dq, T_MAX)
        R = 1.0 if a[i] != K0[i] else 0.0
        u[i] = r[i] * (1 - W_D * D / T_MAX - W_L * loss - W_R * R)
    return u


PROFILES = list(itertools.product(range(NK), repeat=NP))     # 3^5 = 243


def payoff_tensor(r, e_up=True):
    U = np.zeros((NK,) * NP + (NP,))
    for a in PROFILES:
        U[a] = payoffs(a, r, e_up)
    return U


def pure_ne(U):
    """All pure NE of a finite game given its payoff tensor U[a1..an, i]."""
    n = U.shape[-1]
    ok = np.ones(U.shape[:-1], bool)
    for i in range(n):
        best = U[..., i].max(axis=i, keepdims=True)
        ok &= np.isclose(U[..., i], best) | (U[..., i] >= best)
    return [tuple(int(x) for x in idx) for idx in np.argwhere(ok)]


def best_response_dynamics(U, start):
    a, path = list(start), [tuple(start)]
    for _ in range(100):
        moved = False
        for i in range(NP):
            vals = [U[tuple(a[:i] + [k] + a[i + 1:])][i] for k in range(NK)]
            k = int(np.argmax(vals))
            if vals[k] > vals[a[i]] + 1e-9:
                a[i] = k; moved = True; path.append(tuple(a))
        if not moved:
            break
    return tuple(a), path


def describe(a):
    return [f"P{i+1}:{LINK[i][a[i]]}" for i in range(NP)]


# ============================== GAME 1 =====================================
def game1(theta):
    r = [R_HI if t else R_LO for t in theta]
    U = payoff_tensor(r, True)
    sw = U.sum(-1)
    ne = pure_ne(U)
    opt = tuple(int(x) for x in np.unravel_index(np.argmax(sw), sw.shape))
    ne_sw = [float(sw[a]) for a in ne]
    br_end, br_path = best_response_dynamics(U, K0)
    return dict(
        theta=theta, rates=r, U=U, ne=ne, ne_sw=ne_sw,
        ne_payoffs=[U[a].round(1).tolist() for a in ne],
        opt=opt, opt_sw=float(sw[opt]), opt_payoffs=U[opt].round(1).tolist(),
        sp_sw=float(sw[tuple(K0)]), sp_payoffs=U[tuple(K0)].round(1).tolist(),
        poa=float(sw[opt] / min(ne_sw)) if ne else None,
        pos=float(sw[opt] / max(ne_sw)) if ne else None,
        br_end=br_end, br_path=br_path)


# ============================== GAME 2 =====================================
TYPE_PROFILES = list(itertools.product([0, 1], repeat=NP))    # 0 = low, 1 = surge
STRATS = list(itertools.product(range(NK), repeat=2))         # s_i = (path|low, path|surge)
NS = len(STRATS)                                             # 9


def game2(p_up, pi_hi):
    """Ex-ante strategic form of the Bayesian game. Returns BNE set and welfare."""
    # u(a, theta) expected over Nature's draw of link E
    EU = np.zeros((NS,) * NP + (NP,))
    strat_arr = np.array(STRATS)                       # (9, 2)
    for th in TYPE_PROFILES:
        r = [R_HI if t else R_LO for t in th]
        prob = np.prod([pi_hi if t else 1 - pi_hi for t in th])
        Uz = p_up * payoff_tensor_cached(tuple(r), True) + (1 - p_up) * payoff_tensor_cached(tuple(r), False)
        idx = [strat_arr[:, th[i]] for i in range(NP)]  # action of each strategy for this type
        EU += prob * Uz[np.ix_(*idx)]
    ne = pure_ne(EU)
    sw = EU.sum(-1)
    opt = tuple(int(x) for x in np.unravel_index(np.argmax(sw), sw.shape))
    return EU, ne, sw, opt


_cache = {}
def payoff_tensor_cached(r, e_up):
    key = (r, e_up)
    if key not in _cache:
        _cache[key] = payoff_tensor(list(r), e_up)
    return _cache[key]


def full_info_benchmarks(p_up, pi_hi):
    """Expected welfare when types and link state are known before routing."""
    ne_best = ne_worst = opt = 0.0
    for th in TYPE_PROFILES:
        r = tuple(R_HI if t else R_LO for t in th)
        prob = np.prod([pi_hi if t else 1 - pi_hi for t in th])
        for z, pz in ((True, p_up), (False, 1 - p_up)):
            U = payoff_tensor_cached(r, z); sw = U.sum(-1)
            ne = pure_ne(U); v = [sw[a] for a in ne]
            ne_best += prob * pz * max(v); ne_worst += prob * pz * min(v)
            opt += prob * pz * sw.max()
    return ne_best, ne_worst, opt


def sname(s, i):
    return f"({LINK[i][STRATS[s][0]]}|L, {LINK[i][STRATS[s][1]]}|H)"


if __name__ == "__main__":
    out = {}
    print("Propagation delay per path (ms):\n", PROP)

    # ---- Game 1: base case = London surge on the east-side groups P3, P5
    theta1 = (0, 0, 1, 0, 1)
    g1 = game1(theta1)
    print("\nGAME 1  theta =", theta1, "rates =", g1["rates"])
    print("shortest-path profile:", describe(K0), "SW =", round(g1["sp_sw"], 1), g1["sp_payoffs"])
    for a, v, pay in zip(g1["ne"], g1["ne_sw"], g1["ne_payoffs"]):
        print("NE:", describe(a), "SW =", round(v, 1), pay)
    print("Optimum:", describe(g1["opt"]), "SW =", round(g1["opt_sw"], 1), g1["opt_payoffs"])
    print("PoA =", g1["poa"], "PoS =", g1["pos"])
    print("BR dynamics:", [describe(a) for a in g1["br_path"]])

    # deviation table at the first NE (for hand verification)
    a = list(g1["ne"][0])
    dev = []
    for i in range(NP):
        row = []
        for k in range(NK):
            b = a.copy(); b[i] = k
            row.append(round(float(g1["U"][tuple(b)][i]), 1))
        dev.append(row)
        print(f"P{i+1} payoff by own path {LINK[i]}:", row)
    out["game1"] = dict(theta=theta1, rates=g1["rates"], prop=PROP.tolist(),
                        sp=describe(K0), sp_sw=g1["sp_sw"], sp_payoffs=g1["sp_payoffs"],
                        ne=[describe(a) for a in g1["ne"]], ne_sw=g1["ne_sw"], ne_payoffs=g1["ne_payoffs"],
                        opt=describe(g1["opt"]), opt_sw=g1["opt_sw"], opt_payoffs=g1["opt_payoffs"],
                        poa=g1["poa"], pos=g1["pos"], br=[describe(a) for a in g1["br_path"]],
                        deviation_table=dev)

    # link loads at NE and optimum
    def loads(a, r):
        L = dict(BG)
        for i in range(NP): L[LINK[i][a[i]]] += r[i]
        return {l: (L[l], tuple(round(x, 3) for x in link_state(L[l]))) for l in LINKS}
    print("loads SP :", loads(K0, g1["rates"]))
    print("loads NE :", loads(g1["ne"][0], g1["rates"]))
    print("loads OPT:", loads(g1["opt"], g1["rates"]))

    # all 32 demand profiles: does a pure NE always exist?
    cnt = []
    for th in TYPE_PROFILES:
        g = game1(th); cnt.append(len(g["ne"]))
    print("pure NE count over all 32 demand profiles: min", min(cnt), "max", max(cnt))
    out["game1"]["ne_count_range"] = [min(cnt), max(cnt)]

    # ---- Game 2: base case
    P_UP, PI_HI = 0.85, 0.3
    EU, ne2, sw2, opt2 = game2(P_UP, PI_HI)
    print(f"\nGAME 2  p_up(E) = {P_UP}, P(surge) = {PI_HI}")
    print("number of pure BNE:", len(ne2))
    for s in ne2:
        print("BNE:", [sname(s[i], i) for i in range(NP)], "E[SW] =", round(float(sw2[s]), 1),
              EU[s].round(1).tolist())
    print("ex-ante team optimum:", [sname(opt2[i], i) for i in range(NP)], round(float(sw2[opt2]), 1))
    fb, fw, fo = full_info_benchmarks(P_UP, PI_HI)
    print("full-info: best NE", round(fb, 1), "worst NE", round(fw, 1), "optimum", round(fo, 1))
    sp_s = tuple(STRATS.index((0, 0)) for _ in range(NP))
    print("always-shortest-path E[SW]:", round(float(sw2[sp_s]), 1), EU[sp_s].round(1).tolist())
    out["game2"] = dict(p_up=P_UP, pi_hi=PI_HI,
                        bne=[[sname(s[i], i) for i in range(NP)] for s in ne2],
                        bne_sw=[float(sw2[s]) for s in ne2],
                        bne_payoffs=[EU[s].round(1).tolist() for s in ne2],
                        team_opt=[sname(opt2[i], i) for i in range(NP)], team_opt_sw=float(sw2[opt2]),
                        sp_sw=float(sw2[sp_s]), sp_payoffs=EU[sp_s].round(1).tolist(),
                        full_info=dict(best_ne=fb, worst_ne=fw, opt=fo))

    # interim check for the first BNE (per player, per type)
    s = ne2[0]
    print("interim expected payoffs at first BNE (rows: player/type, cols: own path):")
    interim = []
    for i in range(NP):
        for t in (0, 1):
            vals = []
            for k in range(NK):
                v = 0.0; norm = 0.0
                for th in TYPE_PROFILES:
                    if th[i] != t: continue
                    pr = np.prod([PI_HI if th[j] else 1 - PI_HI for j in range(NP) if j != i])
                    r = tuple(R_HI if x else R_LO for x in th)
                    a = [STRATS[s[j]][th[j]] for j in range(NP)]; a[i] = k
                    u = P_UP * payoff_tensor_cached(r, True)[tuple(a)][i] + \
                        (1 - P_UP) * payoff_tensor_cached(r, False)[tuple(a)][i]
                    v += pr * u
                vals.append(round(float(v), 1))
            interim.append(dict(player=i + 1, type="H" if t else "L", paths=LINK[i], values=vals,
                                chosen=LINK[i][STRATS[s[i]][t]]))
            print(f" P{i+1} {'H' if t else 'L'}", dict(zip(LINK[i], vals)), "-> plays", LINK[i][STRATS[s[i]][t]])
    out["game2"]["interim"] = interim

    # ---- sweep of p_up (world-model predicted availability of E)
    sweep = []
    for p in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
        EU, ne, sw, opt = game2(p, PI_HI)
        use_E = []
        for s in ne:
            # expected offered traffic on E
            m = 0.0
            for i in range(NP):
                for t, pt in ((0, 1 - PI_HI), (1, PI_HI)):
                    if LINK[i][STRATS[s[i]][t]] == "E":
                        m += pt * (R_HI if t else R_LO)
            use_E.append(m)
        fb, fw, fo = full_info_benchmarks(p, PI_HI)
        row = dict(p=p, n_bne=len(ne), bne_sw_min=float(min(sw[s] for s in ne)) if ne else None,
                   bne_sw_max=float(max(sw[s] for s in ne)) if ne else None,
                   team_opt=float(sw[opt]), E_load_min=min(use_E) if ne else None,
                   E_load_max=max(use_E) if ne else None, full_opt=fo, full_ne_worst=fw)
        sweep.append(row)
        print("p=%.2f  #BNE=%d  E[SW] BNE %.1f-%.1f  team opt %.1f  full-info opt %.1f  E-load %.0f-%.0f" % (
            p, len(ne), row["bne_sw_min"], row["bne_sw_max"], fo if False else row["team_opt"], fo,
            row["E_load_min"], row["E_load_max"]))
    out["sweep"] = sweep
    json.dump(out, open("hw4_results.json", "w"), indent=1, default=float)
