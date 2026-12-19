# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-11 (분산·대규모) + A3C + MuZero 블록.
# 분산 구조는 한 프로세스에서 재현한다: K개의 actor(worker)가 각자 환경과 (늦게 동기화되는) 파라미터 사본을 갖고 차례로 step한다.
# 실제 병렬 실행은 아니지만 알고리즘의 차이(V-trace 보정, 늦은 정책, 우선순위 replay, 기울기 평균, 선점)는 그대로 들어 있다.

# ====================================================================== 분산 actor-critic (A3C, IMPALA, SEED-RL, APPO, DPPO, DD-PPO)
DIST_AC = '''


# ======================================================================
# 신경망 (의사코드 Input): actor-critic
# ======================================================================
class ActorCritic(nn.Module):
    def __init__(self, space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(space)
        d = self.enc.out_dim
#@if game in ("mc", "cp")
        out = int(act_space.n)
#@else
        out = int(act_space.shape[0])
        self.log_std = nn.Parameter(torch.full((out,), -0.5))
#@endif
        self.pi = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
        self.v = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def dist(self, s):
        x = self.pi(self.enc(s))
#@if game in ("mc", "cp")
        return torch.distributions.Categorical(logits=x)
#@else
        return torch.distributions.Independent(torch.distributions.Normal(x, self.log_std.exp().expand_as(x)), 1)
#@endif

    def value(self, s):
        return self.v(self.enc(s)).squeeze(-1)


class Actor:
    """actor(worker) 하나: 자기 환경, 현재 관측, episode 누적값. 시드는 첫 reset에만 준다."""

    def __init__(self, k, seed):
        self.env = make_env()
        self.env.action_space.seed(seed + k)
        self.s, _ = self.env.reset(seed=seed + k)
        self.ret, self.len = 0.0, 0


def run_actor(actor, net, n, device, rec, counter, low=None, high=None):
    """net(정책 사본)으로 최대 n step. 반환: dict of lists (s, a, r, s2, term, end, logp)."""
    out = {k: [] for k in ("s", "a", "r", "s2", "term", "end", "logp")}
    for _ in range(n):
        with torch.no_grad():
            d = net.dist(torch.as_tensor(np.asarray(actor.s), dtype=torch.float32, device=device).unsqueeze(0))
            a = d.sample()
            logp = float(d.log_prob(a))
        a = a[0].cpu().numpy()
#@if game in ("mc", "cp")
        a_env = int(a)
#@else
        a_env = np.clip(a, low, high)
#@endif
        s2, r, terminated, truncated, _ = actor.env.step(a_env)
        for k, v in zip(out, (actor.s, a, float(r), s2, float(terminated), float(terminated or truncated), logp)):
            out[k].append(v)
        actor.ret += float(r)
        actor.len += 1
        counter[0] += 1
        actor.s = s2
        if terminated or truncated:
            rec.episode(counter[0], actor.ret, actor.len, is_success(terminated, r))
            actor.s, _ = actor.env.reset()
            actor.ret, actor.len = 0.0, 0
    return out


def to_batch(rolls, device):
    """K개의 같은 길이 rollout → (K, T, ...) 텐서."""
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
#@if game in ("mc", "cp")
    adt = torch.long
#@else
    adt = torch.float32
#@endif
    return {k: T([r[k] for r in rolls], adt if k == "a" else torch.float32) for k in rolls[0]}


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(actors=2, rollout_len=min(cfg.get("rollout_len", 64), 64), epochs=min(cfg.get("epochs", 1), 2))
    seed_everything(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    probe = make_env()
    space, act_space = probe.observation_space, probe.action_space
#@if game in ("mc", "cp")
    low = high = None
#@else
    low, high = act_space.low, act_space.high
#@endif
    probe.close()
    import copy

    # [PC:input] networks, actors
    net = ActorCritic(space, act_space, cfg["hidden"]).to(device)
    K = cfg["actors"]
    actors = [Actor(k, seed) for k in range(K)]
    counter = [0]
    # [PC:params] parameters
    gamma, beta = cfg["gamma"], cfg["entropy_coef"]
#@if mode == "a3c"
    opt = optim.RMSprop(net.parameters(), lr=cfg["lr"], alpha=0.99, eps=1e-5)   # 공유 RMSProp
    local = copy.deepcopy(net)
#@else
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
#@endif
#@if mode in ("impala", "appo")
    copies = [copy.deepcopy(net) for _ in range(K)]                              # actor별 늦은 사본 μ
#@endif
#@if mode == "ddppo"
    speed = np.random.default_rng(seed).uniform(0.5, 1.5, K)                   # worker별 속도 (고정): 느린 worker가 선점됨
#@endif
    updates = 0
    # [PC:loop] iterations
    while counter[0] < total_steps:
#@if mode == "a3c"
        for k in range(K):
            # [PC:sync] worker k: copy of the global parameters
            local.load_state_dict(net.state_dict())
            # [PC:rollout] up to t_max steps
            ro = {kk: [] for kk in ("s", "a", "r", "s2", "term", "end", "logp")}
            for _ in range(cfg["t_max"]):
                step = run_actor(actors[k], local, 1, device, rec, counter, low, high)
                for kk in ro:
                    ro[kk] += step[kk]
                if step["end"][-1]:
                    break
            S = torch.as_tensor(np.asarray(ro["s"]), dtype=torch.float32, device=device)
            Aa = torch.as_tensor(np.asarray(ro["a"]), device=device)
            # [PC:returns] n-step returns
            with torch.no_grad():
                R = 0.0 if ro["term"][-1] else float(local.value(torch.as_tensor(np.asarray(ro["s2"][-1:]), dtype=torch.float32, device=device)))
            rets = []
            for r in reversed(ro["r"]):
                R = r + gamma * R
                rets.insert(0, R)
            rets = torch.as_tensor(rets, dtype=torch.float32, device=device)
            # [PC:grads] gradients on the local copy
            d = local.dist(S)
            v = local.value(S)
            adv = (rets - v).detach()
            loss = -(d.log_prob(Aa) * adv).mean() - beta * d.entropy().mean() + 0.5 * ((rets - v) ** 2).mean()
            local.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(local.parameters(), 40.0)
            # [PC:apply] apply to the global parameters
            for gp, lp in zip(net.parameters(), local.parameters()):
                gp.grad = lp.grad.clone()
            opt.step()
            opt.zero_grad()
            updates += 1
#@elif mode in ("impala", "seed", "appo")
        # [PC:act] unrolls from the K actors
#@if mode == "seed"
        rolls = [run_actor(actors[k], net, cfg["rollout_len"], device, rec, counter, low, high) for k in range(K)]
#@else
        rolls = [run_actor(actors[k], copies[k], cfg["rollout_len"], device, rec, counter, low, high) for k in range(K)]
#@endif
        b = to_batch(rolls, device)
        Kb, T_ = b["r"].shape
        # [PC:vtrace] V-trace targets
        with torch.no_grad():
            d_now = net.dist(b["s"])
            logp_now = d_now.log_prob(b["a"])
            v = net.value(b["s"])
            v_next = net.value(b["s2"])
            ratio = torch.exp(logp_now - b["logp"])
            rho, c = ratio.clamp(max=cfg["rho_bar"]), ratio.clamp(max=cfg["c_bar"])
            delta = rho * (b["r"] + gamma * (1 - b["term"]) * v_next - v)
            acc, vs_m_v = torch.zeros(Kb, device=device), torch.zeros_like(v)
            for t in reversed(range(T_)):
                acc = delta[:, t] + gamma * (1 - b["end"][:, t]) * c[:, t] * acc
                vs_m_v[:, t] = acc
            vs = v + vs_m_v
            vs_next = torch.cat([vs[:, 1:], v_next[:, -1:]], 1)
            vs_next = torch.where(b["end"] > 0, v_next, vs_next)
            pg_adv = rho * (b["r"] + gamma * (1 - b["term"]) * vs_next - v)
#@if mode == "appo"
        # [PC:update] PPO epochs with V-trace advantages
        flat = {k: x.reshape(Kb * T_, *x.shape[2:]) for k, x in b.items()}
        adv_f, vs_f = pg_adv.reshape(-1), vs.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(Kb * T_, device=device).chunk(cfg["minibatches"]):
                d = net.dist(flat["s"][idx])
                r_ = torch.exp(d.log_prob(flat["a"][idx]) - flat["logp"][idx])
                surr = torch.min(r_ * adv_f[idx], r_.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * adv_f[idx])
                loss = -surr.mean() + 0.5 * ((net.value(flat["s"][idx]) - vs_f[idx]) ** 2).mean() - beta * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
#@else
        # [PC:update] learner step
        d = net.dist(b["s"])
        loss = -(d.log_prob(b["a"]) * pg_adv).mean() + 0.5 * ((vs - net.value(b["s"])) ** 2).mean() - beta * d.entropy().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 40.0)
        opt.step()
#@endif
        updates += 1
        # [PC:refresh] actor copies
#@if mode != "seed"
        if updates % cfg["refresh"] == 0:
            for cp in copies:
                cp.load_state_dict(net.state_dict())
#@endif
#@else
        # [PC:collect] rollouts from the K workers
#@if mode == "dppo"
        rolls = [run_actor(actors[k], net, cfg["rollout_len"], device, rec, counter, low, high) for k in range(K)]
#@else
        rng_p = np.random.default_rng(seed * 1000 + updates)
        rolls = [{k: [] for k in ("s", "a", "r", "s2", "term", "end", "logp")} for _ in range(K)]
        while sum(len(r["r"]) >= cfg["rollout_len"] for r in rolls) < cfg["preempt"] * K:
            for k in range(K):
                if len(rolls[k]["r"]) < cfg["rollout_len"] and rng_p.random() < speed[k] / 1.5:
                    step = run_actor(actors[k], net, 1, device, rec, counter, low, high)
                    for kk in step:
                        rolls[k][kk] += step[kk]
        rolls = [r for r in rolls if len(r["r"]) > 0]
#@endif
        # [PC:gae] GAE per worker
        data = []
        for ro in rolls:
            Tn = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
            S, S2, R_, TE, EN = Tn(ro["s"]), Tn(ro["s2"]), Tn(ro["r"]), Tn(ro["term"]), Tn(ro["end"])
#@if game in ("mc", "cp")
            Aa = Tn(ro["a"], torch.long)
#@else
            Aa = Tn(ro["a"])
#@endif
            with torch.no_grad():
                v, vn = net.value(S), net.value(S2)
                delta = R_ + gamma * (1 - TE) * vn - v
                adv, last = torch.zeros_like(R_), 0.0
                for t in reversed(range(len(R_))):
                    last = delta[t] + gamma * cfg["gae_lambda"] * (1 - EN[t]) * last
                    adv[t] = last
            data.append(dict(s=S, a=Aa, logp=Tn(ro["logp"]), adv=(adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv,
                             ret=adv + v))
        # [PC:epochs] epochs and minibatch indices
        for _ in range(cfg["epochs"]):
            parts = [torch.randperm(len(dd["adv"]), device=device).chunk(cfg["minibatches"]) for dd in data]
            for m in range(cfg["minibatches"]):
                opt.zero_grad()
                # [PC:worker_grad] each worker's gradient
                for dd, pp in zip(data, parts):
                    if m >= len(pp):
                        continue
                    idx = pp[m]
                    d = net.dist(dd["s"][idx])
                    r_ = torch.exp(d.log_prob(dd["a"][idx]) - dd["logp"][idx])
                    surr = torch.min(r_ * dd["adv"][idx], r_.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * dd["adv"][idx])
                    loss = -surr.mean() + 0.5 * ((net.value(dd["s"][idx]) - dd["ret"][idx]) ** 2).mean() - beta * d.entropy().mean()
                    (loss / len(data)).backward()                                           # 평균 = all-reduce / 서버 합산
                # [PC:reduce] averaged gradient, one step
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        updates += 1
#@endif
        if updates % cfg["log_every"] == 0:
            print(f"[dist] step={counter[0]} updates={updates} last_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"loss={float(loss.detach()):.4f}", flush=True)
    for a in actors:
        a.env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== 분산 가치 기반 (GORILA, Ape-X, Ape-X DPG, QT-Opt)
DIST_VALUE = '''


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
def mlp(i, o, hidden):
    return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o))
#@if mode == "apex" and game == "mc"


class DuelingQ(nn.Module):
    def __init__(self, enc, n_act, hidden):
        super().__init__()
        self.enc = enc
        self.body = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.val, self.adv = nn.Linear(hidden, 1), nn.Linear(hidden, n_act)

    def forward(self, s):
        h = self.body(self.enc(s))
        a = self.adv(h)
        return self.val(h) + a - a.mean(-1, keepdim=True)
#@endif


class Replay:
    """공유 replay. prioritized=True이면 비례 우선순위 (p^α 표본, 중요도 가중치 (1/(N p))^β)."""

    def __init__(self, cap, prioritized, alpha):
        self.cap, self.prioritized, self.alpha = cap, prioritized, alpha
        self.data, self.prio, self.ptr = [None] * cap, np.zeros(cap), 0
        self.size = 0

    def add(self, tr, priority=1.0):
        self.data[self.ptr] = tr
        self.prio[self.ptr] = (abs(priority) + 1e-6) ** self.alpha
        self.ptr, self.size = (self.ptr + 1) % self.cap, min(self.size + 1, self.cap)

    def sample(self, B, rng, beta):
        if self.prioritized:
            p = self.prio[:self.size] / self.prio[:self.size].sum()
            idx = rng.choice(self.size, B, p=p)
            w = (self.size * p[idx]) ** (-beta)
            w = w / w.max()
        else:
            idx, w = rng.integers(0, self.size, B), np.ones(B)
        cols = list(zip(*[self.data[i] for i in idx]))
        return idx, [np.asarray(c, dtype=np.float32) for c in cols], w.astype(np.float32)

    def update(self, idx, td):
        self.prio[idx] = (np.abs(td) + 1e-6) ** self.alpha


class NStep:
    """actor별 n-step 묶음: (s, a, Σ γ^i r_i, s_n, γ^k, terminated)."""

    def __init__(self, n, gamma):
        self.n, self.gamma, self.buf = n, gamma, deque()

    def push(self, s, a, r, s2, term, end):
        self.buf.append((s, a, r, s2, term))
        out = []
        while self.buf and (len(self.buf) >= self.n or end):
            R, g, last = 0.0, 1.0, None
            for (_, _, ri, s2i, ti) in self.buf:
                R += g * ri
                g *= self.gamma
                last = (s2i, ti)
                if ti:
                    break
            s0, a0 = self.buf[0][0], self.buf[0][1]
            out.append((s0, a0, R, last[0], g, float(last[1])))
            self.buf.popleft()
            if not end:
                break
        return out


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(actors=2, warmup=300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    K = cfg["actors"]
    envs = [make_env() for _ in range(K)]
    obs = []
    for k, e in enumerate(envs):
        e.action_space.seed(seed + k)
        obs.append(e.reset(seed=seed + k)[0])
    space, act_space = envs[0].observation_space, envs[0].action_space
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    ep_ret, ep_len = [0.0] * K, [0] * K

    # [PC:input] networks, actors, replay
#@if game == "mc"
    n_act = int(act_space.n)
#@if mode == "apex"
    q = DuelingQ(ObsEncoder(space), n_act, cfg["hidden"]).to(device)
#@else
    q = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], n_act, cfg["hidden"])).to(device)
#@endif
    params = list(q.parameters())
    q_targ = copy.deepcopy(q)
    copies = [copy.deepcopy(q) for _ in range(K)]
#@if mode == "apex"
    eps_k = [cfg["eps_base"] ** (1 + 7 * k / max(1, K - 1)) for k in range(K)]                 # actor별 ε
#@endif
#@elif mode == "apex"
    ad = int(act_space.shape[0])
    lo, hi = T(act_space.low), T(act_space.high)
    enc = ObsEncoder(space).to(device)
    mu = nn.Sequential(enc, mlp(space.shape[0], ad, cfg["hidden"]), nn.Tanh()).to(device)
    qc = mlp(space.shape[0] + ad, 1, cfg["hidden"]).to(device)
    Qf = lambda net, s, a: net(torch.cat([enc(s).detach(), a], -1)).squeeze(-1)
    mu_t, qc_t = copy.deepcopy(mu), copy.deepcopy(qc)
    copies = [copy.deepcopy(mu) for _ in range(K)]
    sigma_k = np.linspace(cfg["sigma_min"], cfg["sigma_max"], K)                               # actor별 잡음 σ
    opt_mu, opt_q = optim.Adam(mu.parameters(), lr=cfg["lr_actor"]), optim.Adam(qc.parameters(), lr=cfg["lr"])
#@else
    ad = int(act_space.shape[0])
    lo, hi = T(act_space.low), T(act_space.high)
    q = nn.Sequential(nn.Identity(), mlp(space.shape[0] + ad, 1, cfg["hidden"])).to(device)
    Qf = lambda net, s, a: net(torch.cat([s, a], -1)).squeeze(-1)
    q_t1, q_t2 = copy.deepcopy(q), copy.deepcopy(q)
    params = list(q.parameters())

    def cem(net, S):
        """CEM argmax_a Q(s, a): S (B, d) → (B, ad)."""
        B = S.shape[0]
        mean, std = torch.zeros(B, ad, device=device), torch.ones(B, ad, device=device)
        for _ in range(cfg["cem_iters"]):
            A = torch.max(torch.min(mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(B, cfg["cem_samples"], ad, device=device), hi), lo)
            sc = Qf(net, S.unsqueeze(1).expand(B, cfg["cem_samples"], S.shape[-1]), A)
            el = A.gather(1, sc.topk(cfg["cem_elites"], 1).indices.unsqueeze(-1).expand(B, cfg["cem_elites"], ad))
            mean, std = el.mean(1), el.std(1) + 1e-3
        return mean
#@endif
#@if not (mode == "apex" and game == "mcc")
    opt = optim.Adam(params, lr=cfg["lr"])
#@endif
#@if mode == "apex"
    D = Replay(cfg["buffer_size"], True, cfg["alpha"])                                    # 우선순위 replay
#@else
    D = Replay(cfg["buffer_size"], False, 0.0)
#@endif
    nsteps = [NStep(cfg["n_step"], cfg["gamma"]) for _ in range(K)]
    # [PC:params] parameters
    B, gamma = cfg["batch_size"], cfg["gamma"]
    step, learn_steps, loss = 0, 0, torch.zeros(())
    # [PC:loop] steps (all actors once per loop)
    while step < total_steps:
        # [PC:actors] one step per actor
        for k in range(K):
            s = obs[k]
            with torch.no_grad():
#@if game == "mc"
#@if mode == "apex"
                eps = eps_k[k]
#@else
                eps = max(cfg["eps_end"], 1.0 - step / cfg["eps_decay"] * (1 - cfg["eps_end"]))
#@endif
                a = int(rng.integers(n_act)) if rng.random() < eps else int(copies[k](T(s).unsqueeze(0)).argmax())
#@elif mode == "apex"
                a = (copies[k](T(s).unsqueeze(0))[0] + sigma_k[k] * torch.randn(ad, device=device)).clamp(lo, hi).cpu().numpy()
#@else
                a = act_space.sample() if (rng.random() < cfg["eps"] or step < cfg["warmup"]) else cem(q, T(s).unsqueeze(0))[0].cpu().numpy()
#@endif
            s2, r, terminated, truncated, _ = envs[k].step(a)
            step += 1
            ep_ret[k] += float(r)
            ep_len[k] += 1
            for tr in nsteps[k].push(s, a, float(r), s2, float(terminated), terminated or truncated):
#@if mode == "apex"
                with torch.no_grad():                                                      # 초기 우선순위: actor 사본으로 |δ|
#@if game == "mc"
                    qs, qn = copies[k](T(tr[0]).unsqueeze(0))[0, tr[1]], copies[k](T(tr[3]).unsqueeze(0)).max()
#@else
                    qs = Qf(qc, T(tr[0]).unsqueeze(0), T(tr[1]).unsqueeze(0))[0]
                    qn = Qf(qc_t, T(tr[3]).unsqueeze(0), mu_t(T(tr[3]).unsqueeze(0)))[0]
#@endif
                    td = float(tr[2] + tr[4] * (1 - tr[5]) * qn - qs)
                D.add(tr, td)
#@else
                D.add(tr)
#@endif
            obs[k] = s2
            if terminated or truncated:
                rec.episode(step, ep_ret[k], ep_len[k], is_success(terminated, r))
                ep_ret[k], ep_len[k] = 0.0, 0
                obs[k] = envs[k].reset()[0]
        if D.size < cfg["warmup"]:
            continue
        for _ in range(cfg["learn_per_loop"]):
            # [PC:learn] learner step
            beta = min(1.0, cfg.get("beta0", 0.4) + step / total_steps * (1 - cfg.get("beta0", 0.4)))
            idx, (s_, a_, R_, s2_, g_, d_), w = D.sample(B, rng, beta)
            S, S2, Rt, G, Dn, W = T(s_), T(s2_), T(R_), T(g_), T(d_), T(w)
#@if game == "mc"
            Aa = torch.as_tensor(a_, device=device).long()
            with torch.no_grad():
#@if mode == "apex"
                a_star = q(S2).argmax(-1, keepdim=True)                                       # double Q
                y = Rt + G * (1 - Dn) * q_targ(S2).gather(1, a_star).squeeze(1)
#@else
                y = Rt + G * (1 - Dn) * q_targ(S2).max(-1).values
#@endif
            qsa = q(S).gather(1, Aa.unsqueeze(1)).squeeze(1)
            td = y - qsa
            loss = (W * F.smooth_l1_loss(qsa, y, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
#@elif mode == "apex"
            Aa = T(a_)
            with torch.no_grad():
                y = Rt + G * (1 - Dn) * Qf(qc_t, S2, mu_t(S2))
            qsa = Qf(qc, S, Aa)
            td = y - qsa
            loss = (W * (qsa - y) ** 2).mean()
            opt_q.zero_grad()
            loss.backward()
            opt_q.step()
            a_loss = -Qf(qc, S, mu(S)).mean()
            opt_mu.zero_grad()
            a_loss.backward()
            opt_mu.step()
            with torch.no_grad():
                for tn, sn in ((mu_t, mu), (qc_t, qc)):
                    for pt, p in zip(tn.parameters(), sn.parameters()):
                        pt.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
#@else
            Aa = T(a_)
            with torch.no_grad():
                a_star = cem(q_t1, S2)
                y = Rt + G * (1 - Dn) * torch.min(Qf(q_t1, S2, a_star), Qf(q_t2, S2, a_star))   # clipped double Q
            qsa = Qf(q, S, Aa)
            td = y - qsa
            loss = F.smooth_l1_loss(qsa, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
#@endif
#@if mode == "apex"
            D.update(idx, td.detach().cpu().numpy())
#@endif
            learn_steps += 1
        # [PC:refresh] refresh the actors and targets
#@if game == "mc"
        if learn_steps % cfg["refresh"] == 0:
            for cp in copies:
                cp.load_state_dict(q.state_dict())
        if learn_steps % cfg["target_update"] == 0:
            q_targ.load_state_dict(q.state_dict())
#@elif mode == "apex"
        if learn_steps % cfg["refresh"] == 0:
            for cp in copies:
                cp.load_state_dict(mu.state_dict())
#@else
        if learn_steps % cfg["target_update"] == 0:
            q_t2.load_state_dict(q_t1.state_dict())
            q_t1.load_state_dict(q.state_dict())
#@endif
        if learn_steps % 5000 == 0:
            print(f"[dist] step={step} learn={learn_steps} last_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"loss={float(loss.detach()):.4f}", flush=True)
    for e in envs:
        e.close()
    rec.close()
'''

# ====================================================================== NGU, Agent57 (MountainCar)
NGU = '''


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
def mlp(i, o, hidden):
    return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o))


class QNet(nn.Module):
    """정책 번호 j(one-hot)를 함께 받는 Q. Agent57은 외적·내적 두 머리."""

    def __init__(self, space, n_act, n_pol, hidden):
        super().__init__()
        self.enc = ObsEncoder(space)
        d = self.enc.out_dim + n_pol
        self.qe = mlp(d, n_act, hidden)
#@if mode == "agent57"
        self.qi = mlp(d, n_act, hidden)
#@endif

    def heads(self, s, j1h):
        x = torch.cat([self.enc(s), j1h], -1)
#@if mode == "agent57"
        return self.qe(x), self.qi(x)
#@else
        return self.qe(x), None
#@endif


def betas_gammas(N, beta, g_max, g_min):
    """NGU의 정책 묶음: β_0 = 0, β_{N−1} = β, 사이는 sigmoid 간격;  γ_j는 g_max에서 g_min으로."""
    b = [0.0] + [beta * float(1 / (1 + np.exp(-10 * (2 * j - (N - 2)) / (N - 2)))) for j in range(1, N - 1)] + [beta]
    g = [1 - np.exp(((N - 1 - j) * np.log(1 - g_max) + j * np.log(1 - g_min)) / (N - 1)) for j in range(N)]
    return np.asarray(b, np.float32), np.asarray(g, np.float32)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    K, N = cfg["actors"], cfg["n_policies"]
    envs = [make_env() for _ in range(K)]
    for k, e in enumerate(envs):
        e.action_space.seed(seed + k)
    space = envs[0].observation_space
    n_act = int(envs[0].action_space.n)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    eye = torch.eye(N, device=device)

    # [PC:input] networks: Q(s, j), embedding + inverse model, RND
    q = QNet(space, n_act, N, cfg["hidden"]).to(device)
    q_targ = copy.deepcopy(q)
    emb = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    inv = mlp(2 * cfg["emb_dim"], n_act, cfg["hidden"]).to(device)
    rnd_t = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    for p in rnd_t.parameters():
        p.requires_grad_(False)
    rnd_p = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    opt = optim.Adam(list(q.parameters()) + list(emb.parameters()) + list(inv.parameters()) + list(rnd_p.parameters()), lr=cfg["lr"])
    # [PC:params] parameters
    beta_j, gamma_j = betas_gammas(N, cfg["beta"], cfg["gamma_max"], cfg["gamma_min"])
    beta_t, gamma_t = T(beta_j), T(gamma_j)
    cap, B = cfg["buffer_size"], cfg["batch_size"]
    buf = {"s": np.zeros((cap, space.shape[0]), np.float32), "a": np.zeros(cap, np.int64), "re": np.zeros(cap, np.float32),
           "ri": np.zeros(cap, np.float32), "s2": np.zeros((cap, space.shape[0]), np.float32), "d": np.zeros(cap, np.float32),
           "j": np.zeros(cap, np.int64)}
    ptr = size = step = 0
    dm2, rnd_mu, rnd_var = 1.0, 0.0, 1.0                                              # kNN 거리², RND 오차의 이동 평균
#@if mode == "agent57"
    window = deque(maxlen=cfg["bandit_window"])                                       # (j, 외적 반환)
#@endif
    first = [True] * K
    loss = torch.zeros(())
    k = 0
    # [PC:loop] episodes (actors in turn)
    while step < total_steps:
        env = envs[k]
        s = env.reset(seed=seed + k)[0] if first[k] else env.reset()[0]
        first[k] = False
        # [PC:choose] policy index for this episode
#@if mode == "agent57"
        if len(window) < N or rng.random() < cfg["bandit_eps"]:
            j = int(rng.integers(N)) if len(window) >= N else len(window)
        else:
            cnt = np.array([sum(1 for jj, _ in window if jj == i) for i in range(N)], dtype=float)
            mean = np.array([np.mean([g for jj, g in window if jj == i]) if cnt[i] else 0.0 for i in range(N)])
            j = int(np.argmax(mean + cfg["bandit_bonus"] * np.sqrt(np.log(len(window)) / np.maximum(cnt, 1))))
#@else
        j = k % N
#@endif
        memory, ep_ret, ep_len = [], 0.0, 0
        # [PC:t_loop] steps
        while True:
            # [PC:act] epsilon-greedy on the policy's Q
            with torch.no_grad():
                qe, qi = q.heads(T(s).unsqueeze(0), eye[j:j + 1])
#@if mode == "agent57"
                qv = qe + beta_t[j] * qi
#@else
                qv = qe
#@endif
            a = int(rng.integers(n_act)) if rng.random() < cfg["eps"] else int(qv.argmax())
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC:intrinsic] episodic novelty x life-long modulation
            with torch.no_grad():
                e2 = emb(T(s2).unsqueeze(0))[0]
                if memory:
                    d2 = ((torch.stack(memory) - e2) ** 2).sum(-1)
                    nn_d2 = torch.topk(d2, min(cfg["knn"], len(memory)), largest=False).values
                    dm2 = 0.99 * dm2 + 0.01 * float(nn_d2.mean())
                    kern = cfg["kernel_eps"] / (nn_d2 / max(dm2, 1e-8) + cfg["kernel_eps"])
                    sim = float(torch.sqrt(kern.sum())) + 1e-3
                    r_ep = 0.0 if sim > cfg["max_sim"] else 1.0 / sim
                else:
                    r_ep = 1.0
                memory.append(e2)
                err = float(((rnd_p(T(s2).unsqueeze(0)) - rnd_t(T(s2).unsqueeze(0))) ** 2).sum())
                rnd_mu = 0.99 * rnd_mu + 0.01 * err
                rnd_var = 0.99 * rnd_var + 0.01 * (err - rnd_mu) ** 2
                alpha = 1 + (err - rnd_mu) / (np.sqrt(rnd_var) + 1e-8)
                r_int = r_ep * float(np.clip(alpha, 1.0, cfg["rnd_cap"]))
            for kk, v in zip(("s", "a", "re", "ri", "s2", "d", "j"), (s, a, float(r), r_int, s2, float(terminated), j)):
                buf[kk][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if size >= cfg["warmup"]:
                # [PC:learn] embedding (inverse dynamics), RND predictor and Q
                idx = rng.integers(0, size, B)
                S, S2, A_ = T(buf["s"][idx]), T(buf["s2"][idx]), torch.as_tensor(buf["a"][idx], device=device)
                Re, Ri, Dn, J = T(buf["re"][idx]), T(buf["ri"][idx]), T(buf["d"][idx]), torch.as_tensor(buf["j"][idx], device=device)
                inv_loss = F.cross_entropy(inv(torch.cat([emb(S), emb(S2)], -1)), A_)
                rnd_loss = ((rnd_p(S2) - rnd_t(S2)) ** 2).sum(-1).mean()
                qe, qi = q.heads(S, eye[J])
                with torch.no_grad():
                    qe2, qi2 = q_targ.heads(S2, eye[J])
                    g = gamma_t[J] * (1 - Dn)
                    # [PC:target] TD targets
#@if mode == "agent57"
                    ye = Re + g * qe2.max(-1).values
                    yi = Ri + g * qi2.max(-1).values
                q_loss = F.smooth_l1_loss(qe.gather(1, A_.unsqueeze(1)).squeeze(1), ye) + \\
                    F.smooth_l1_loss(qi.gather(1, A_.unsqueeze(1)).squeeze(1), yi)
#@else
                    y = Re + beta_t[J] * Ri + g * qe2.max(-1).values
                q_loss = F.smooth_l1_loss(qe.gather(1, A_.unsqueeze(1)).squeeze(1), y)
#@endif
                loss = q_loss + inv_loss + rnd_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_targ.load_state_dict(q.state_dict())
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        # [PC:bandit] after the episode
#@if mode == "agent57"
        window.append((j, ep_ret))
#@endif
        k = (k + 1) % K
        if len(rec.returns) % 20 == 0:
            print(f"[ngu] step={step} return={ep_ret:.1f} policy={j} r_int={r_int:.3f} loss={float(loss.detach()):.4f}", flush=True)
    for e in envs:
        e.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== MuZero (FrozenLake, CartPole, MountainCar)
MUZERO = '''


# ======================================================================
# 신경망 (의사코드 Input): 표현 h, 동역학 g, 예측 f
# ======================================================================
def h_tf(x):
    """MuZero 값 변환 h(x) = sign(x)(√(|x|+1) − 1) + εx (값·보상 목표를 이 척도로 학습)."""
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1) - 1) + 0.001 * x


def h_inv(y):
    eps = 0.001
    return torch.sign(y) * (((torch.sqrt(1 + 4 * eps * (torch.abs(y) + 1 + eps)) - 1) / (2 * eps)) ** 2 - 1)


def scale01(x):
    """은닉 상태를 [0, 1]로 (원 논문과 같은 min-max)."""
    mn, mx = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - mn) / (mx - mn + 1e-5)


class MuZeroNet(nn.Module):
    def __init__(self, space, n_act, hidden, latent):
        super().__init__()
        self.n_act = n_act
        self.enc = ObsEncoder(space)
        self.h = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.g = nn.Sequential(nn.Linear(latent + n_act, hidden), nn.ELU(), nn.Linear(hidden, latent + 1))
        self.f = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, n_act + 1))

    def represent(self, o):
        return scale01(self.h(self.enc(o)))

    def dynamics(self, s, a):
        x = self.g(torch.cat([s, F.one_hot(a, self.n_act).float()], -1))
        return scale01(x[..., :-1]), x[..., -1]                  # 다음 은닉, 보상 (h 척도)

    def predict(self, s):
        x = self.f(s)
        return x[..., :-1], x[..., -1]                           # 정책 logits, 값 (h 척도)


class Node:
    __slots__ = ("prior", "state", "reward", "children", "N", "W")

    def __init__(self, prior):
        self.prior, self.state, self.reward, self.children, self.N, self.W = prior, None, 0.0, {}, 0, 0.0

    def value(self):
        return self.W / self.N if self.N else 0.0


class MinMax:
    def __init__(self):
        self.lo, self.hi = float("inf"), -float("inf")

    def update(self, v):
        self.lo, self.hi = min(self.lo, v), max(self.hi, v)

    def norm(self, v):
        return (v - self.lo) / (self.hi - self.lo) if self.hi > self.lo else v


@torch.no_grad()
def mcts(net, obs, cfg, rng, device, add_noise):
    """pUCT 탐색. 반환: (방문 분포, 루트 값)."""
    root = Node(1.0)
    root.state = net.represent(torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device).unsqueeze(0))
    logits, v = net.predict(root.state)
    pri = torch.softmax(logits, -1)[0].cpu().numpy()
    if add_noise:
        pri = (1 - cfg["noise_frac"]) * pri + cfg["noise_frac"] * rng.dirichlet([cfg["dirichlet"]] * len(pri))
    root.children = {a: Node(float(p)) for a, p in enumerate(pri)}
    mm = MinMax()
    for _ in range(cfg["simulations"]):
        node, path, acts = root, [root], []
        while node.children and node.state is not None:
            tot = np.sqrt(node.N)
            best, best_s = None, -1e9
            for a, ch in node.children.items():
                q = mm.norm(ch.reward + cfg["gamma"] * ch.value()) if ch.N else 0.0
                sc = q + cfg["pucb_c"] * ch.prior * tot / (1 + ch.N)
                if sc > best_s:
                    best, best_s = a, sc
            acts.append(best)
            node = node.children[best]
            path.append(node)
        parent = path[-2]
        s_next, r = net.dynamics(parent.state, torch.as_tensor([acts[-1]], device=device))
        node.state, node.reward = s_next, float(h_inv(r)[0])
        logits, v = net.predict(s_next)
        node.children = {a: Node(float(p)) for a, p in enumerate(torch.softmax(logits, -1)[0].cpu().numpy())}
        value = float(h_inv(v)[0])
        for nd in reversed(path):                                 # 할인 값 역전파
            nd.W += value
            nd.N += 1
            mm.update(nd.reward + cfg["gamma"] * nd.value())
            value = nd.reward + cfg["gamma"] * value
    visits = np.array([root.children[a].N for a in range(len(root.children))], dtype=np.float32)
    return visits / visits.sum(), root.value()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(simulations=8, warmup=200)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_act = int(env.action_space.n)

    # [PC:input] networks, replay of games
    net = MuZeroNet(env.observation_space, n_act, cfg["hidden"], cfg["latent"]).to(device)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    games = deque(maxlen=cfg["buffer_games"])
    # [PC:params] parameters
    Kun, nst, gamma, B = cfg["unroll"], cfg["n_step"], cfg["gamma"], cfg["batch_size"]
    step, first, loss = 0, True, torch.zeros(())

    def sample_batch():
        obs, acts, tz, tr, tp, mask = [], [], [], [], [], []
        weights = np.array([len(g["a"]) for g in games], dtype=float)
        for gi in rng.choice(len(games), B, p=weights / weights.sum()):
            g = games[gi]
            L = len(g["a"])
            t = int(rng.integers(L))
            obs.append(g["o"][t])
            a_seq, z_seq, r_seq, p_seq, m_seq = [], [], [], [], []
            for k in range(Kun + 1):
                i = t + k
                # n-step 목표: 실제 보상 + 루트 값으로 bootstrap (episode 끝이 terminated면 0)
                if i < L:
                    end = min(i + nst, L)
                    z = sum(gamma ** (j - i) * g["r"][j] for j in range(i, end))
                    if end < L or not g["term"]:
                        z += gamma ** (end - i) * (g["v"][end] if end < L else g["v_last"])
                    z_seq.append(z)
                    p_seq.append(g["pi"][i])
                    m_seq.append(1.0)
                else:
                    z_seq.append(0.0)
                    p_seq.append(np.ones(n_act, np.float32) / n_act)
                    m_seq.append(0.0)
                if k > 0:
                    r_seq.append(g["r"][i - 1] if i - 1 < L else 0.0)
                if k < Kun:
                    a_seq.append(g["a"][i] if i < L else int(rng.integers(n_act)))
            acts.append(a_seq)
            tz.append(z_seq)
            tr.append(r_seq)
            tp.append(p_seq)
            mask.append(m_seq)
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return T(obs), torch.as_tensor(np.asarray(acts), device=device).long(), T(tz), T(tr), T(tp), T(mask)

    # [PC:loop] episodes
    while step < total_steps:
        o = env.reset(seed=seed)[0] if first else env.reset()[0]
        first = False
        g = {"o": [], "a": [], "r": [], "pi": [], "v": [], "term": False, "v_last": 0.0}
        ep_ret = 0.0
        frac = step / total_steps
        temp = 1.0 if frac < 0.5 else (0.5 if frac < 0.75 else 0.25)
        # [PC:t_loop] steps
        while True:
            # [PC:search] MCTS
            pi, root_v = mcts(net, o, cfg, rng, device, add_noise=True)
            # [PC:act] act from the visit counts
            p = pi ** (1 / temp)
            a = int(rng.choice(n_act, p=p / p.sum()))
            o2, r, terminated, truncated, _ = env.step(a)
            for kk, v in zip(("o", "a", "r", "pi", "v"), (np.asarray(o, dtype=np.float32), a, float(r), pi, root_v)):
                g[kk].append(v)
            step += 1
            ep_ret += float(r)
            o = o2
            if len(games) > 0 and step >= cfg["warmup"] and step % cfg["train_every"] == 0:
                # [PC:train] unrolled training
                O, Aa, Z, Rr, Pt, M = sample_batch()
                s = net.represent(O)
                logits, v = net.predict(s)
                # [PC:loss] policy, value, reward losses
                loss = (-(Pt[:, 0] * F.log_softmax(logits, -1)).sum(-1) * M[:, 0]).mean() + ((h_tf(Z[:, 0]) - v) ** 2 * M[:, 0]).mean()
                for k in range(Kun):
                    s, r_pred = net.dynamics(s, Aa[:, k])
                    s.register_hook(lambda grad: grad * 0.5)                  # 은닉 상태 기울기 ½ (원 논문)
                    logits, v = net.predict(s)
                    lk = (-(Pt[:, k + 1] * F.log_softmax(logits, -1)).sum(-1) * M[:, k + 1]).mean() + \\
                        ((h_tf(Z[:, k + 1]) - v) ** 2 * M[:, k + 1]).mean() + ((h_tf(Rr[:, k]) - r_pred) ** 2).mean()
                    loss = loss + lk / Kun
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if terminated or truncated:
                break
        g["term"] = bool(terminated)
        if not terminated:
            g["v_last"] = mcts(net, o, cfg, rng, device, add_noise=False)[1]
        games.append(g)
        rec.episode(step, ep_ret, len(g["a"]), is_success(terminated, r))
        if len(rec.returns) % 10 == 0:
            print(f"[muzero] step={step} return={ep_ret:.1f} temp={temp} loss={float(loss.detach()):.4f}", flush=True)
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''
