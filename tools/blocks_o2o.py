# -*- coding: utf-8 -*-
# WG-RL-13 rl37: 오프라인 → 온라인 (WG-RL-09). J13 RLPD (MCC·HC), J14 Cal-QL (MCC·HC), J15 HIL-SERL (IP·HC, 모의 개입).
# 데이터셋 D는 WG-RL-09 오프라인 모델과 같은 함수(collect_dataset: 무작위·규칙·잡음 규칙 1/3씩)로 만든다.
# 예산 --steps = 온라인 환경 step 수 (Cal-QL의 오프라인 사전 학습 gradient step = offline_ratio × --steps). 기록 = 온라인 episode 반환.
from blocks_wg09 import OFFLINE

DATASET = OFFLINE[:OFFLINE.index("# ======================================================================\n# 신경망 정의")]

O2O = DATASET + '''
# ======================================================================
# 온라인 SAC 부품 (관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1] → 환경 범위로 곱함)
# ======================================================================


class Actor(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))

    def forward(self, s, deterministic=False):
        mu, ls = self.net(s).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = mu if deterministic else mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (torch.distributions.Normal(mu, ls.exp()).log_prob(u) - torch.log(1 - a ** 2 + 1e-6)).sum(-1)
        return a, logp


class QEnsemble(nn.Module):
    """critic 앙상블 E개 (LayerNorm, RLPD). 반환 (E, B)."""

    def __init__(self, n, m, h, E, layer_norm=True):
        super().__init__()
        ln = (lambda: nn.LayerNorm(h)) if layer_norm else (lambda: nn.Identity())
        self.qs = nn.ModuleList([nn.Sequential(nn.Linear(n + m, h), ln(), nn.ReLU(), nn.Linear(h, h), ln(), nn.ReLU(),
                                               nn.Linear(h, 1)) for _ in range(E)])

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])


class Buffer:
    def __init__(self, n, m, cap):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.mc = np.zeros(cap, np.float32)                        # Cal-QL: 할인 return-to-go (데이터셋만)
        self.cap, self.n = cap, 0

    def add(self, s, a, r, s2, d, mc=0.0):
        j = self.n % self.cap
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j], self.mc[j] = s, a, r, s2, d, mc
        self.n += 1

    def sample(self, k, rng, device):
        idx = rng.integers(0, min(self.n, self.cap), k)
        f = lambda x: torch.as_tensor(x[idx], device=device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d), f(self.mc)


def returns_to_go(data, eps, gamma):
    """데이터셋 episode별 할인 return-to-go (Cal-QL의 행동 정책 가치 V_μ 추정)."""
    g = np.zeros(len(data["rew"]), np.float32)
    for start, length, _, _ in eps:
        acc = 0.0
        for t in reversed(range(start, start + length)):
            acc = data["rew"][t] + gamma * acc * (1 - data["done"][t])
            g[t] = acc
    return g


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(data_episodes=6, utd=2, batch_size=64, offline_ratio=0.2, ensemble=min(cfg["ensemble"], 4))
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    hi = env.action_space.high.astype(np.float32)
    gamma, B, E = cfg["gamma"], cfg["batch_size"], cfg["ensemble"]
    # [PC:data] offline dataset D (random / rule / noisy rule episodes, 1/3 each); observation statistics from D
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    mean, std = data["obs"].mean(0), data["obs"].std(0) + 1e-3
    norm = lambda x: ((np.asarray(x) - mean) / std).astype(np.float32)
    off = Buffer(n, m, len(data["rew"]) + total_steps + 1)
    mc = returns_to_go(data, eps, gamma)
#@if method == "hilserl"
    # demos = rule-policy episodes only (kind 1); interventions are added to this buffer during training
    keep = np.zeros(len(data["rew"]), bool)
    for start, length, _, kind in eps:
        keep[start:start + length] = kind == 1
#@else
    keep = np.ones(len(data["rew"]), bool)
#@endif
    for i in np.flatnonzero(keep):
        off.add(norm(data["obs"][i]), data["act"][i] / hi, data["rew"][i], norm(data["next_obs"][i]), data["done"][i], mc[i])
    on = Buffer(n, m, total_steps + 1)
    # [PC:input] actor π_θ, critic ensemble Q_1 … Q_E (LayerNorm), target critics, temperature α
    actor = Actor(n, m, cfg["hidden"]).to(device)
    critic = QEnsemble(n, m, cfg["hidden"], E, cfg["layer_norm"]).to(device)
    target = copy.deepcopy(critic)
    aopt, copt = optim.Adam(actor.parameters(), lr=cfg["lr"]), optim.Adam(critic.parameters(), lr=cfg["lr"])
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    alpha_opt = optim.Adam([log_alpha], lr=cfg["lr"])
    # [PC:params] parameters
    t0 = time.time()

    def batch(half_off):
        """대칭 표본: 오프라인(또는 시연) B/2 + 온라인 B/2. 온라인이 아직 적으면 오프라인만."""
        if on.n < B or not half_off:
            return off.sample(B, rng, device)
        a, b = off.sample(B // 2, rng, device), on.sample(B - B // 2, rng, device)
        return tuple(torch.cat([x, y]) for x, y in zip(a, b))

    def update(bs, ba, br, bs2, bd, bmc, cql=False, actor_too=True):
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = actor(bs2)
            idx = torch.as_tensor(rng.choice(E, cfg["subset"], replace=False), device=device)
            qt = target(bs2, a2)[idx].min(0).values                  # 무작위 부분 집합 최솟값 (REDQ/RLPD)
            y = br + gamma * (1 - bd) * (qt - alpha * lp2)
        q = critic(bs, ba)
        loss = ((q - y) ** 2).mean(1).sum()
#@if method == "calql"
        if cql:
            # Cal-QL: CQL 밀어 내리기 항에서 π 행동의 Q를 V_μ(s) (데이터 return-to-go) 아래로는 누르지 않는다
            k = cfg["n_actions"]
            sr = bs.repeat_interleave(k, 0)
            with torch.no_grad():
                a_pi, _ = actor(sr)
            a_rand = torch.rand_like(a_pi) * 2 - 1
            q_pi = critic(sr, a_pi).view(E, -1, k)
            q_pi = torch.maximum(q_pi, bmc.view(1, -1, 1))            # 보정 (calibration)
            q_rand = critic(sr, a_rand).view(E, -1, k)
            lse = torch.logsumexp(torch.cat([q_pi, q_rand], -1), -1) - np.log(2 * k)
            loss = loss + cfg["cql_alpha"] * (lse - q).mean(1).sum()
#@endif
        copt.zero_grad()
        loss.backward()
        copt.step()
        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target.parameters()):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
        if actor_too:
            an, lp = actor(bs)
            aloss = (alpha * lp - critic(bs, an).mean(0)).mean()
            aopt.zero_grad()
            aloss.backward()
            aopt.step()
            al = -(log_alpha * (lp.detach() - m)).mean()
            alpha_opt.zero_grad()
            al.backward()
            alpha_opt.step()
        return float(loss.detach())

#@if method == "calql"
    # [PC:pretrain] offline pre-training on D with the calibrated CQL critic loss
    n_off = int(cfg["offline_ratio"] * total_steps)
    for g in range(1, n_off + 1):
        lq = update(*off.sample(B, rng, device), cql=True)
        if g % 5000 == 0 or g == n_off:
            print(f"[{name}] offline step {g}/{n_off} critic={lq:.3f} ({time.time() - t0:.0f}s)", flush=True)
#@endif
    s, _ = env.reset(seed=seed)
    ret, length, lq, n_int, n_int_ep = 0.0, 0, 0.0, 0, 0
    # [PC:loop] online environment steps
    for step in range(1, total_steps + 1):
        x = norm(s)
#@if method == "hilserl"
        # [PC:intervene] simulated human intervention: the rule policy takes over with a probability that decays to 0
        p_int = cfg["intervene0"] * max(0.0, 1 - step / (cfg["intervene_until"] * total_steps))
        if rng.random() < p_int:
            a_env = rule_action(env, s, length)
            a = np.clip(a_env / hi, -1, 1).astype(np.float32)
            intervened = True
        else:
            intervened = False
#@else
        intervened = False
#@endif
        if not intervened:
            # [PC:act] a ~ π_θ(· | s)
            with torch.no_grad():
                a = actor(torch.as_tensor(x, device=device)[None])[0][0].cpu().numpy()
            a_env = hi * a
        s2, r, terminated, truncated, _ = env.step(a_env.astype(np.float32))
        on.add(x, a, r, norm(s2), float(terminated))
#@if method == "hilserl"
        if intervened:
            off.add(x, a, r, norm(s2), float(terminated))               # 개입 transition은 시연 버퍼에도 넣는다
            n_int, n_int_ep = n_int + 1, n_int_ep + 1
#@endif
        s, ret, length = s2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} step={step} critic={lq:.3f} alpha={log_alpha.exp().item():.3f}"
                  + (f" interventions={n_int_ep}" if n_int_ep else "") + f" ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, length, n_int_ep = 0.0, 0, 0
        # [PC:update] G critic updates per step on symmetric batches (B/2 from D, B/2 online), then one actor update
        for g in range(cfg["utd"]):
            lq = update(*batch(True), cql=cfg.get("online_cql", False), actor_too=(g == cfg["utd"] - 1))
    env.close()
    rec.close()
'''
