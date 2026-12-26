# -*- coding: utf-8 -*-
# WG-RL-13 rl31: F21 Residual RL (WG-RL-05, InvertedPendulum·HalfCheetah), P13 Online Policy Adaptation = RMA (WG-RL-12, 엔진 힘이
# 바뀌는 MountainCarContinuous). 둘 다 SAC가 핵심 (tanh Gaussian, 쌍 Q, 자동 α).
from blocks_wg12 import MCC_TASKS

SAC_CORE = '''

class Actor(nn.Module):
    """tanh Gaussian 정책. 마지막 층을 0으로 두면 처음 평균 행동 = 0."""

    def __init__(self, n, m, h, zero_last=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))
        if zero_last:                                        # 잔차: 평균 0, 처음 표준편차 e^−2 ≈ 0.14 (기존 제어기를 망가뜨리지 않게)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
            self.net[-1].bias.data[m:] = -2.0

    def forward(self, s, deterministic=False):
        mu, ls = self.net(s).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = mu if deterministic else mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q2 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Replay:
    def __init__(self, n, m, cap):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.cap, self.i, self.n = cap, 0, 0

    def add(self, s, a, r, s2, d):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s, a, r, s2, d
        self.i, self.n = (j + 1) % self.cap, min(self.n + 1, self.cap)

    def sample(self, k, rng, device):
        idx = rng.integers(0, self.n, k)
        f = lambda x: torch.as_tensor(x[idx], device=device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d)


class SAC:
    """SAC 갱신 한 번 (Haarnoja 2018, 자동 α: 목표 엔트로피 −m). extra_params는 actor·critic 손실로 같이 학습할 모듈."""

    def __init__(self, n, m, cfg, device, zero_last=False, extra_params=()):
        self.actor, self.critic = Actor(n, m, cfg["hidden"], zero_last).to(device), Critic(n, m, cfg["hidden"]).to(device)
        self.target = copy.deepcopy(self.critic)
        self.aopt = optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.copt = optim.Adam(list(self.critic.parameters()) + list(extra_params), lr=cfg["lr"])
        self.log_alpha = torch.full((1,), float(np.log(cfg["alpha0"])), device=device, requires_grad=True)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=cfg["lr"])
        self.m, self.cfg = m, cfg

    def update(self, s, a, r, s2, d, actor_too=True):
        cfg, alpha = self.cfg, self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = self.actor(s2.detach())
            q1t, q2t = self.target(s2.detach(), a2)
            y = r + cfg["gamma"] * (1 - d) * (torch.min(q1t, q2t) - alpha * lp2)
        q1, q2 = self.critic(s, a)
        closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.copt.zero_grad()
        closs.backward()
        self.copt.step()
        if actor_too:
            an, lp = self.actor(s.detach())
            q1n, q2n = self.critic(s.detach(), an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            self.aopt.zero_grad()
            aloss.backward()
            self.aopt.step()
            al = -(self.log_alpha * (lp.detach() - self.m)).mean()
            self.alpha_opt.zero_grad()
            al.backward()
            self.alpha_opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
        return float(closs)
'''

RESIDUAL = SAC_CORE + '''

# ======================================================================
# 기존 제어기 (의사코드 Input: π_base) — 일부러 완벽하지 않은 것
# ======================================================================
#@if game == "ip"
BASE_GAIN = 0.2 * np.array([0.5, 8.0, 0.5, 1.0])     # 오프라인 자료 규칙 이득의 0.2배: 혼자서는 평균 약 135 step에 쓰러짐


def base_action(s, t):
    return np.clip([BASE_GAIN @ np.asarray(s, dtype=np.float64)], -3.0, 3.0).astype(np.float32)


def features(s, t):
    return np.asarray(s, np.float32)
#@else
GAIT_PERIOD = 12                                        # 오프라인 자료의 사인파 보행 (혼자서 반환 약 1,450)
GAIT_PHASE = np.array([4.96, 0.14, 3.87, 1.57, 5.69, 3.08], dtype=np.float32)
GAIT_AMP = np.array([0.84, 0.88, 1.00, 0.99, 0.94, 0.85], dtype=np.float32)


def base_action(s, t):
    return np.clip(GAIT_AMP * np.sin(2 * np.pi * t / GAIT_PERIOD + GAIT_PHASE), -1, 1).astype(np.float32)


def features(s, t):
    """잔차 정책이 보행 위상을 알도록 sin·cos(2πt/주기)를 붙인다."""
    ph = 2 * np.pi * t / GAIT_PERIOD
    return np.concatenate([np.asarray(s, np.float32), [np.sin(ph), np.cos(ph)]]).astype(np.float32)
#@endif


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    lo, hi = env.action_space.low, env.action_space.high
    m = env.action_space.shape[0]
    s, _ = env.reset(seed=seed)
    n = len(features(s, 0))
    # [PC:input] base controller π_base, residual SAC policy π_θ (mean 0 at the start), critics
    sac = SAC(n, m, cfg, device, zero_last=True)
    # [PC:params] parameters
    buf = Replay(n, m, total_steps + 1)
    t, ret, length, t0, closs = 0, 0.0, 0, time.time(), 0.0
    x = features(s, t)
    # [PC:loop] environment steps
    for step in range(1, total_steps + 1):
        # [PC:act] a = π_base(s) + scale · δ,  δ ~ π_θ (δ = 0 during the warm-up)
        if step <= cfg["warmup"]:
            delta = np.zeros(m, np.float32)
        else:
            with torch.no_grad():
                delta = sac.actor(torch.as_tensor(x, device=device)[None])[0][0].cpu().numpy()
        a = np.clip(base_action(s, t) + hi * cfg["residual_scale"] * delta, lo, hi).astype(np.float32)
        s2, r, terminated, truncated, _ = env.step(a)
        t += 1
        x2 = features(s2, t)
        buf.add(x, delta, r, x2, float(terminated))
        s, x, ret, length = s2, x2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} critic={closs:.3f} "
                  f"alpha={sac.log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            t, ret, length = 0, 0.0, 0
            x = features(s, t)
        if step < cfg["batch_size"]:
            continue
        # [PC:update] SAC update on the residual (critic only during the warm-up: burn-in)
        closs = sac.update(*buf.sample(cfg["batch_size"], rng, device), actor_too=step > cfg["warmup"])
    env.close()
    rec.close()
'''

RMA = MCC_TASKS + SAC_CORE + '''


class History:
    """적응 모듈 입력: 최근 k step의 (s, a) (episode 시작에서는 0으로 채움)."""

    def __init__(self, k, n, m):
        self.k, self.buf = k, np.zeros((k, n + m), np.float32)

    def reset(self):
        self.buf[:] = 0.0

    def push(self, s, a):
        self.buf = np.roll(self.buf, -1, 0)
        self.buf[-1] = np.concatenate([s, a])

    def get(self):
        return self.buf.reshape(-1).copy()


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64, test_tasks=2)
    rec = Recorder(out_dir, name, seed)
    n, m, zd, k = 2, 1, cfg["z_dim"], cfg["history"]
    p_lo, p_hi = cfg["power_min"], cfg["power_max"]
    e_of = lambda p: np.array([(p - p_lo) / (p_hi - p_lo) * 2 - 1], np.float32)      # 특권 정보 e (정규화한 엔진 힘)
    # [PC:input] environment-factor encoder μ(e) → z, base policy π(s, z) with SAC critics, adaptation module φ(history) → ẑ
    mu = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, zd)).to(device)
    sac = SAC(n + zd, m, cfg, device, extra_params=mu.parameters())
    phi = nn.Sequential(nn.Linear(k * (n + m), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, zd)).to(device)
    phi_opt = optim.Adam(phi.parameters(), lr=cfg["lr"])
    # [PC:params] parameters
    buf = Replay(n + 1, m, total_steps + 1)                       # 상태 + e를 저장하고 z = μ(e)는 갱신 때 다시 계산
    hist = History(k, n, m)
    teacher_steps = int(cfg["teacher_frac"] * total_steps)
    step, first, t0 = 0, True, time.time()

    def z_of(e_batch):
        return mu(e_batch)

    # [PC:phase1] phase 1: train π and μ with SAC over random tasks (privileged e known)
    while step < teacher_steps:
        power = rng.uniform(p_lo, p_hi)
        env = make_task(power)
        s, _ = env.reset(seed=seed if first else int(rng.integers(1 << 30)))
        first, e, ret, length = False, e_of(power), 0.0, 0
        while True:
            with torch.no_grad():
                z = z_of(torch.as_tensor(e, device=device)[None])
                a = env.action_space.sample() if step < cfg["warmup"] else \\
                    sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z], -1))[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
            buf.add(np.concatenate([s, e]), a, r, np.concatenate([s2, e]), float(terminated))
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if step >= cfg["batch_size"]:
                bs, ba, br, bs2, bd = buf.sample(cfg["batch_size"], rng, device)
                z_b = z_of(bs[:, n:])
                sac.update(torch.cat([bs[:, :n], z_b], -1), ba, br, torch.cat([bs2[:, :n], z_b], -1), bd, actor_too=step > cfg["warmup"])
            if terminated or truncated or step >= teacher_steps:
                break
        env.close()
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] phase1 episode {len(rec.returns)} power={power:.5f} return={ret:.1f} step={step} ({time.time() - t0:.0f}s)", flush=True)
    # [PC:phase2] phase 2: train φ to regress z = μ(e) from the history, acting with π(s, ẑ) (π, μ frozen)
    while step < total_steps:
        power = rng.uniform(p_lo, p_hi)
        env = make_task(power)
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        hist.reset()
        with torch.no_grad():
            z_true = z_of(torch.as_tensor(e_of(power), device=device)[None])
        H, ret, length, lossv = [], 0.0, 0, 0.0
        while True:
            h = hist.get()
            H.append(h)
            with torch.no_grad():
                z_hat = phi(torch.as_tensor(h, device=device)[None])
                a = sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z_hat], -1), deterministic=True)[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
            hist.push(s, a)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        env.close()
        Hb = torch.as_tensor(np.asarray(H), device=device)
        for _ in range(cfg["adapt_epochs"]):
            i = torch.as_tensor(rng.integers(0, len(Hb), min(len(Hb), 256)), device=device)
            lossv = F.mse_loss(phi(Hb[i]), z_true.expand(len(i), -1))
            phi_opt.zero_grad()
            lossv.backward()
            phi_opt.step()
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] phase2 episode {len(rec.returns)} power={power:.5f} return={ret:.1f} adapt_loss={float(lossv):.4f} ({time.time() - t0:.0f}s)", flush=True)
    # 의사코드 밖: 새 과제(시험 엔진 힘)에서 배포 성능 → normalized = 100 (반환 − 무작위) / (규칙 − 무작위)
    trng = np.random.default_rng(seed + 50_000)
    res, rnd, rule = [], [], []
    for j in range(cfg["test_tasks"]):
        power = trng.uniform(p_lo, p_hi)
        for kind in range(3):
            env = make_task(power)
            env.action_space.seed(seed + 60_000 + j)
            s, _ = env.reset(seed=seed + 70_000 + j)
            hist.reset()
            ret = 0.0
            while True:
                if kind == 0:
                    with torch.no_grad():
                        z_hat = phi(torch.as_tensor(hist.get(), device=device)[None])
                        a = sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z_hat], -1), deterministic=True)[0][0].cpu().numpy()
                elif kind == 1:
                    a = env.action_space.sample()
                else:
                    a = rule_action(s)
                s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
                hist.push(s, np.asarray(a, np.float32).reshape(-1))
                s, ret = s2, ret + float(r)
                if terminated or truncated:
                    break
            env.close()
            (res, rnd, rule)[kind].append(ret)
    extra = dict(test_return=round(float(np.mean(res)), 3), random_return=round(float(np.mean(rnd)), 3),
                 rule_return=round(float(np.mean(rule)), 3),
                 normalized=round(100 * (np.mean(res) - np.mean(rnd)) / (np.mean(rule) - np.mean(rnd)), 2))
    print(f"[{name}] test tasks: deployed={extra['test_return']} random={extra['random_return']} rule={extra['rule_return']} "
          f"normalized={extra['normalized']}", flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
'''
