# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-06 세계 모델 2차 (rl29): W11 World Models, W12 PETS, W13 MBPO, W14 PILCO, W15 TD-MPC, W16 TD-MPC2.
# 공통: 예산 --steps = 환경 step 수, 결과는 Recorder(train.csv, summary.json). 스모크(--steps <= 2600)는 크기만 줄인다.
from blocks_wg06 import BO_UTILS

# ====================================================================== 확률적 앙상블 (PETS, MBPO 공통)
ENSEMBLE = '''

class EnsembleLinear(nn.Module):
    """E개 선형층을 한 번에 (가중치 (E, in, out), 입력 (E, B, in))."""

    def __init__(self, E, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.randn(E, i, o) / np.sqrt(i))
        self.b = nn.Parameter(torch.zeros(E, 1, o))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class ProbEnsemble(nn.Module):
    """확률적 앙상블 (Chua 2018): 구성원마다 N(μ, σ²) 출력, log σ²는 학습한 [min, max] 안으로 부드럽게 제한.
    입력은 (s, a) 정규화, 출력은 (Δs[, r]) 정규화."""

    def __init__(self, E, i, o, hidden, device):
        super().__init__()
        self.E, self.o = E, o
        self.net = nn.ModuleList([EnsembleLinear(E, i, hidden), EnsembleLinear(E, hidden, hidden),
                                  EnsembleLinear(E, hidden, hidden), EnsembleLinear(E, hidden, 2 * o)])
        self.max_lv = nn.Parameter(torch.full((1, 1, o), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, o), -10.0))
        self.register_buffer("in_mu", torch.zeros(i))
        self.register_buffer("in_sd", torch.ones(i))
        self.register_buffer("out_mu", torch.zeros(o))
        self.register_buffer("out_sd", torch.ones(o))
        self.to(device)

    def fit_norm(self, X, Y):
        self.in_mu.copy_(X.mean(0))
        self.in_sd.copy_(X.std(0) + 1e-6)
        self.out_mu.copy_(Y.mean(0))
        self.out_sd.copy_(Y.std(0) + 1e-6)

    def forward(self, x):
        """x (E, B, i) 원래 단위 → 정규화 공간의 (μ, log σ²)."""
        h = (x - self.in_mu) / self.in_sd
        for k, layer in enumerate(self.net):
            h = layer(h)
            if k < len(self.net) - 1:
                h = F.silu(h)
        mu, lv = h.split(self.o, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        lv = self.min_lv + F.softplus(lv - self.min_lv)
        return mu, lv

    def loss(self, x, y):
        mu, lv = self(x)
        yn = (y - self.out_mu) / self.out_sd
        nll = (((mu - yn) ** 2) * torch.exp(-lv) + lv).mean()
        return nll + 0.01 * (self.max_lv.sum() - self.min_lv.sum())

    def sample(self, x):
        """원래 단위의 표본 (구성원별 입력 x (E, B, i))."""
        mu, lv = self(x)
        y = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return y * self.out_sd + self.out_mu


def train_ensemble(model, opt, X, Y, updates, batch, rng):
    """구성원마다 따로 뽑은 minibatch (bootstrap)로 NLL 최소화."""
    n = len(X)
    model.fit_norm(X, Y)
    last = 0.0
    for _ in range(updates):
        idx = torch.as_tensor(rng.integers(0, n, (model.E, batch)), device=X.device)
        loss = model.loss(X[idx], Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    return last
'''

# ====================================================================== W12 PETS
PETS = ENSEMBLE + '''

# ======================================================================
# 알려진 보상·종료 함수 (PETS 원 논문처럼 보상은 학습하지 않는다)
# ======================================================================
#@if game == "cp"
def step_reward(s, a, s2, alive):
    """CartPole: 살아 있는 step마다 1, 종료 = |x| > 2.4 또는 |θ| > 0.2095."""
    dead = (s2[:, 0].abs() > 2.4) | (s2[:, 2].abs() > 0.2095)
    return alive.float(), alive & ~dead


def env_action(a):
    """연속 계획값 a ∈ [−1, 1] → 이산 행동 (a > 0 이면 오른쪽)."""
    return int(a[0] > 0)


def model_action(a):
    return torch.sign(a) + (a == 0).float()
#@else
def step_reward(s, a, s2, alive):
    """HalfCheetah: 앞 방향 속도(다음 관측 8번 = x 속도) − 0.1|u|², 종료 없음."""
    return (s2[:, 8] - 0.1 * (a ** 2).sum(-1)) * alive.float(), alive


def env_action(a):
    return a.astype(np.float32)


def model_action(a):
    return a
#@endif


@torch.no_grad()
def plan_cem(model, s, mean, cfg, device, m):
    """CEM + TS∞ 전파: 후보 N개 × 입자 P개, 입자 p는 구성원 p mod E에 고정. 점수 = 입자 평균 반환."""
    N, P, H, E = cfg["candidates"], cfg["particles"], cfg["horizon"], model.E
    std = torch.full_like(mean, 0.5)
    for _ in range(cfg["cem_iters"]):
        acts = (mean + std * torch.randn(N, H, m, device=device)).clamp(-1, 1)
        x = torch.as_tensor(s, device=device, dtype=torch.float32).expand(N * P, -1).clone()
        alive = torch.ones(N * P, dtype=torch.bool, device=device)
        ret = torch.zeros(N * P, device=device)
        for h in range(H):
            a = model_action(acts[:, h].repeat_interleave(P, 0))
            inp = torch.cat([x, a], -1).view(N, P, -1).transpose(0, 1).reshape(P, N, -1)
            inp = inp.reshape(E, P // E * N, -1)
            ds = model.sample(inp).view(P, N, -1).transpose(0, 1).reshape(N * P, -1)
            x2 = x + ds
            r, alive = step_reward(x, a, x2, alive)
            ret += r
            x = x2
        score = ret.view(N, P).mean(1)
        elite = acts[score.topk(cfg["elites"]).indices]
        mean = 0.1 * mean + 0.9 * elite.mean(0)
        std = 0.1 * std + 0.9 * elite.std(0).clamp_min(0.02)
    return mean


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(candidates=40, particles=cfg["ensemble"], horizon=8, cem_iters=2, model_updates=50, prefill=500)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n = env.observation_space.shape[0]
    m = 1 if isinstance(env.action_space, gym.spaces.Discrete) else env.action_space.shape[0]
    # [PC:input] probabilistic ensemble
    model = ProbEnsemble(cfg["ensemble"], n + m, n, cfg["hidden"], device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    # [PC:params] parameters
    S, A, S2 = [], [], []
    step, first, t0 = 0, True, time.time()
    # [PC:prefill] random episodes
    while step < min(cfg["prefill"], total_steps):
        s, _ = env.reset(seed=seed if first else None)
        first, ret, length = False, 0.0, 0
        while True:
            a_env = env.action_space.sample()
            a = np.array([1.0 if a_env == 1 else -1.0]) if m == 1 and not hasattr(a_env, "__len__") else np.asarray(a_env)
            s2, r, terminated, truncated, _ = env.step(a_env)
            S.append(s); A.append(a); S2.append(s2)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
    # [PC:loop] episodes
    while step < total_steps:
        # [PC:train] fit the ensemble on all data
        X = torch.as_tensor(np.concatenate([np.asarray(S), np.asarray(A)], 1), device=device, dtype=torch.float32)
        Y = torch.as_tensor(np.asarray(S2) - np.asarray(S), device=device, dtype=torch.float32)
        nll = train_ensemble(model, opt, X, Y, cfg["model_updates"], cfg["batch_size"], rng)
        s, _ = env.reset()
        mean = torch.zeros(cfg["horizon"], m, device=device)
        ret, length = 0.0, 0
        # [PC:t_loop] each step
        while True:
            # [PC:plan] CEM over action sequences, TS-inf particles
            mean = plan_cem(model, s, mean, cfg, device, m)
            # [PC:act] execute the first action, shift the mean
            a = mean[0].cpu().numpy()
            a_env = env_action(a)
            s2, r, terminated, truncated, _ = env.step(a_env)
            S.append(s); A.append(model_action(torch.as_tensor(a)).numpy()); S2.append(s2)
            mean = torch.cat([mean[1:], torch.zeros(1, m, device=device)])
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} model_nll={nll:.3f} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()
'''

# ====================================================================== W13 MBPO
MBPO = ENSEMBLE + '''

class Actor(nn.Module):
    """tanh Gaussian 정책 (SAC)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))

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


#@if game == "mcc"
def model_done(s2):
    """MountainCarContinuous 종료 = 위치 >= 0.45 (알려진 종료 함수, MBPO 원 구현과 같음)."""
    return (s2[:, 0] >= 0.45).float()
#@else
def model_done(s2):
    return torch.zeros(len(s2), device=s2.device)
#@endif


class Buffer:
    def __init__(self, n, m, cap, device):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.cap, self.i, self.full, self.device = cap, 0, False, device

    def add_batch(self, s, a, r, s2, d):
        for k in range(len(s)):
            j = self.i
            self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s[k], a[k], r[k], s2[k], d[k]
            self.i = (j + 1) % self.cap
            self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, k, rng):
        idx = rng.integers(0, len(self), k)
        f = lambda x: torch.as_tensor(x[idx], device=self.device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(updates_per_step=2, rollout_batch=500, model_updates=50, warmup=500, model_train_every=500)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    hi = float(env.action_space.high[0])
    # [PC:input] ensemble model (Δs, r), SAC actor and twin critics
    model = ProbEnsemble(cfg["ensemble"], n + m, n + 1, cfg["model_hidden"], device)
    mopt = optim.Adam(model.parameters(), lr=cfg["model_lr"], weight_decay=1e-5)
    actor, critic = Actor(n, m, cfg["hidden"]).to(device), Critic(n, m, cfg["hidden"]).to(device)
    target = copy.deepcopy(critic)
    aopt, copt = optim.Adam(actor.parameters(), lr=cfg["lr"]), optim.Adam(critic.parameters(), lr=cfg["lr"])
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    alpha_opt = optim.Adam([log_alpha], lr=cfg["lr"])
    # [PC:params] parameters
    real = Buffer(n, m, total_steps + 1, device)
    fake = Buffer(n, m, cfg["rollout_batch"] * cfg["rollout_length"] * cfg["model_retain"], device)
    s, _ = env.reset(seed=seed)
    ret, length, t0, nll = 0.0, 0, time.time(), float("nan")
    # [PC:loop] environment steps
    for step in range(1, total_steps + 1):
        # [PC:act] act with the policy (uniform random during warm-up)
        if step <= cfg["warmup"]:
            a = env.action_space.sample() / hi
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0][0].cpu().numpy()
        s2, r, terminated, truncated, _ = env.step((a * hi).astype(np.float32))
        real.add_batch([s], [a], [r], [s2], [float(terminated)])
        s, ret, length = s2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} step={step} model_nll={nll:.3f} alpha={log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, length = 0.0, 0
        if step < cfg["warmup"]:
            continue
        if step % cfg["model_train_every"] == 0 or step == cfg["warmup"]:
            # [PC:model] fit the ensemble on the real data
            k = len(real)
            X = torch.as_tensor(np.concatenate([real.s[:k], real.a[:k]], 1), device=device)
            Y = torch.as_tensor(np.concatenate([real.s2[:k] - real.s[:k], real.r[:k, None]], 1), device=device)
            nll = train_ensemble(model, mopt, X, Y, cfg["model_updates"], cfg["batch_size"], rng)
            # [PC:rollout] branched k-step model rollouts from real states
            with torch.no_grad():
                ss = real.sample(cfg["rollout_batch"], rng)[0]
                for _ in range(cfg["rollout_length"]):
                    aa = actor(ss)[0]
                    out = model.sample(torch.cat([ss, aa], -1).expand(model.E, -1, -1))
                    pick = out[torch.as_tensor(rng.integers(0, model.E, len(ss)), device=device), torch.arange(len(ss), device=device)]
                    s2m, rm = ss + pick[:, :n], pick[:, n]
                    dm = model_done(s2m)
                    fake.add_batch(ss.cpu().numpy(), aa.cpu().numpy(), rm.cpu().numpy(), s2m.cpu().numpy(), dm.cpu().numpy())
                    keep = dm < 0.5
                    if keep.sum() == 0:
                        break
                    ss = s2m[keep]
        # [PC:sac] SAC updates on a mix of real and model data
        for _ in range(cfg["updates_per_step"]):
            nr = int(cfg["batch_size"] * cfg["real_ratio"])
            b1, b2 = real.sample(nr, rng), fake.sample(cfg["batch_size"] - nr, rng)
            bs, ba, br, bs2, bd = (torch.cat([x, y]) for x, y in zip(b1, b2))
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = actor(bs2)
                q1t, q2t = target(bs2, a2)
                y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            q1, q2 = critic(bs, ba)
            closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            copt.zero_grad()
            closs.backward()
            copt.step()
            an, lp = actor(bs)
            q1n, q2n = critic(bs, an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            aopt.zero_grad()
            aloss.backward()
            aopt.step()
            al = -(log_alpha * (lp.detach() - m)).mean()
            alpha_opt.zero_grad()
            al.backward()
            alpha_opt.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target.parameters()):
                    tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
    env.close()
    rec.close()
'''

# ====================================================================== W14 PILCO
PILCO = '''

def safe_cholesky(K):
    """수치적으로 양의 정부호가 아니면 대각에 jitter를 키워 가며 다시 (가까운 입력이 겹칠 때)."""
    eye = torch.eye(K.shape[-1], device=K.device)
    for jitter in (1e-4, 1e-3, 1e-2, 1e-1):
        L, info = torch.linalg.cholesky_ex(K + jitter * eye)
        if int(info.max()) == 0:
            return L
    return torch.linalg.cholesky(K + eye)


class GP(nn.Module):
    """출력 차원마다 따로인 정확한 GP (SE-ARD 커널). 입력·목표는 정규화한 값."""

    def __init__(self, D, O, device):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(O, D, device=device))
        self.log_sf = nn.Parameter(torch.zeros(O, device=device))
        self.log_sn = nn.Parameter(torch.full((O,), -2.0, device=device))

    def kern(self, A, B):
        """(O, n, m) 공분산."""
        ell = self.log_ell.exp()[:, None, :]
        d = ((A[None, :, None, :] - B[None, None, :, :]) / ell[:, :, None, :]) ** 2
        return self.log_sf.exp()[:, None, None] ** 2 * torch.exp(-0.5 * d.sum(-1))

    def nll(self, X, Y):
        K = self.kern(X, X) + (self.log_sn.exp() ** 2 + 1e-5)[:, None, None] * torch.eye(len(X), device=X.device)
        L = safe_cholesky(K)
        a = torch.cholesky_solve(Y.T.unsqueeze(-1), L)
        return (0.5 * (Y.T.unsqueeze(1) @ a).squeeze() + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(-1)).sum() / len(X)

    def condition(self, X, Y):
        with torch.no_grad():
            K = self.kern(X, X) + (self.log_sn.exp() ** 2 + 1e-5)[:, None, None] * torch.eye(len(X), device=X.device)
            self.L = safe_cholesky(K)
            self.alpha = torch.cholesky_solve(Y.T.unsqueeze(-1), self.L)
        self.X = X

    def predict(self, x):
        """x (P, D) → 평균 (P, O), 분산 (P, O). 정책 파라미터로 미분 가능."""
        k = self.kern(self.X, x)                                   # (O, n, P)
        mean = (k.transpose(1, 2) @ self.alpha).squeeze(-1).T
        v = torch.cholesky_solve(k, self.L)
        var = self.log_sf.exp()[:, None] ** 2 - (k * v).sum(1) + self.log_sn.exp()[:, None] ** 2
        return mean, var.T.clamp_min(1e-6)


class RBFPolicy(nn.Module):
    """PILCO RBF 제어기: ũ = Σ_i w_i exp(−½‖(s − c_i)/λ‖²),  u = u_max (9 sin ũ + sin 3ũ) / 8."""

    def __init__(self, centers, m, u_max):
        super().__init__()
        self.c = nn.Parameter(centers.clone())
        self.log_l = nn.Parameter(torch.zeros(centers.shape[1], device=centers.device))
        self.w = nn.Parameter(0.1 * torch.randn(len(centers), m, device=centers.device))
        self.u_max = u_max

    def forward(self, s):
        phi = torch.exp(-0.5 * (((s[:, None, :] - self.c[None]) / self.log_l.exp()) ** 2).sum(-1))
        u = phi @ self.w
        return self.u_max * (9 * torch.sin(u) + torch.sin(3 * u)) / 8


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(policy_iters=10, particles=16, gp_iters=20, horizon=min(cfg["horizon"], 20))
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    u_max = float(env.action_space.high[0])
    target = torch.as_tensor(cfg["target"], device=device, dtype=torch.float32)
    wcost = torch.as_tensor(cfg["cost_weights"], device=device, dtype=torch.float32)
    # [PC:input] GP dynamics model, RBF policy, saturating cost
    gp = GP(n + m, n, device)
    policy = None
    # [PC:params] parameters
    S, A, S2, starts = [], [], [], []
    step, first, t0 = 0, True, time.time()
    # [PC:loop] episodes (the first one with random actions)
    while step < total_steps:
        s, _ = env.reset(seed=seed if first else None)
        first, ret, length = False, 0.0, 0
        starts.append(s)
        # [PC:rollout] run the current policy on the real system
        while True:
            if policy is None:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    a = policy(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(a.astype(np.float32))
            S.append(s); A.append(a); S2.append(s2)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
        if step >= total_steps:
            break
        # [PC:learn_model] learn the GP dynamics (marginal likelihood)
        Xa = np.concatenate([np.asarray(S), np.asarray(A)], 1).astype(np.float32)
        Ya = (np.asarray(S2) - np.asarray(S)).astype(np.float32)
        if len(Xa) > cfg["max_points"]:                            # 최근 절반 + 나머지에서 무작위 (정확한 GP 크기 제한)
            k = cfg["max_points"] // 2
            idx = np.concatenate([np.arange(len(Xa) - k, len(Xa)), rng.choice(len(Xa) - k, cfg["max_points"] - k, replace=False)])
            Xa, Ya = Xa[idx], Ya[idx]
        xm, xs = Xa.mean(0), Xa.std(0) + 1e-6
        ym, ys = Ya.mean(0), Ya.std(0) + 1e-6
        X = torch.as_tensor((Xa - xm) / xs, device=device)
        Y = torch.as_tensor((Ya - ym) / ys, device=device)
        gopt = optim.Adam(gp.parameters(), lr=0.05)
        for _ in range(cfg["gp_iters"]):
            loss = gp.nll(X, Y)
            gopt.zero_grad()
            loss.backward()
            gopt.step()
        gp.condition(X, Y)
        xm_t, xs_t = torch.as_tensor(xm, device=device), torch.as_tensor(xs, device=device)
        ym_t, ys_t = torch.as_tensor(ym, device=device), torch.as_tensor(ys, device=device)
        # [PC:policy] policy improvement: particle rollouts through the GP, gradient of the expected cost
        if policy is None:
            policy = RBFPolicy(torch.as_tensor(np.asarray(S)[rng.choice(len(S), cfg["basis"])], device=device, dtype=torch.float32), m, u_max)
        popt = optim.Adam(policy.parameters(), lr=cfg["policy_lr"])
        s0 = torch.as_tensor(np.asarray(starts), device=device, dtype=torch.float32)
        mu0, sd0 = s0.mean(0), s0.std(0) + 1e-3 if len(s0) > 1 else torch.full((n,), 0.01, device=device)
        for _ in range(cfg["policy_iters"]):
            x = mu0 + sd0 * torch.randn(cfg["particles"], n, device=device)
            J = 0.0
            for h in range(cfg["horizon"]):
                u = policy(x)
                mean, var = gp.predict((torch.cat([x, u], -1) - xm_t) / xs_t)
                x = x + (mean + var.sqrt() * torch.randn_like(mean)) * ys_t + ym_t
                J = J + (1 - torch.exp(-0.5 * (wcost * (x - target) ** 2).sum(-1))).mean()
            popt.zero_grad()
            (J / cfg["horizon"]).backward()
            popt.step()
        print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} data={len(X)} "
              f"predicted_cost={float(J) / cfg['horizon']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()
'''

# ====================================================================== W15 TD-MPC, W16 TD-MPC2
TDMPC = '''

#@if version == 2
def mlp(i, o, h, out_act=None):
    """TD-MPC2: Linear + LayerNorm + Mish."""
    layers = [nn.Linear(i, h), nn.LayerNorm(h), nn.Mish(), nn.Linear(h, h), nn.LayerNorm(h), nn.Mish(), nn.Linear(h, o)]
    return nn.Sequential(*layers, *([out_act] if out_act else []))


class SimNorm(nn.Module):
    """잠재를 V개씩 묶어 softmax (simplicial normalization)."""

    def __init__(self, V=8):
        super().__init__()
        self.V = V

    def forward(self, z):
        s = z.shape
        return F.softmax(z.view(*s[:-1], -1, self.V), -1).view(s)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


class TwoHot:
    """이산 회귀: symlog 공간의 등간격 bin, 목표는 인접 두 bin에 나눈 확률 (교차 엔트로피)."""

    def __init__(self, bins, lo, hi, device):
        self.b = torch.linspace(lo, hi, bins, device=device)

    def target(self, x):
        x = symlog(x).clamp(self.b[0], self.b[-1])
        i = torch.searchsorted(self.b, x).clamp(1, len(self.b) - 1)
        lo, hi = self.b[i - 1], self.b[i]
        w = (x - lo) / (hi - lo)
        t = torch.zeros(*x.shape, len(self.b), device=x.device)
        t.scatter_(-1, (i - 1).unsqueeze(-1), (1 - w).unsqueeze(-1))
        t.scatter_add_(-1, i.unsqueeze(-1), w.unsqueeze(-1))
        return t

    def value(self, logits):
        return symexp((F.softmax(logits, -1) * self.b).sum(-1))

    def loss(self, logits, x):
        return -(self.target(x) * F.log_softmax(logits, -1)).sum(-1)
#@else
def mlp(i, o, h, out_act=None):
    layers = [nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o)]
    return nn.Sequential(*layers, *([out_act] if out_act else []))
#@endif


class TOLD(nn.Module):
    """잠재 모델: encoder h(s), dynamics d(z, a), reward R(z, a), Q(z, a) 여럿, 정책 π(z)."""

    def __init__(self, n, m, cfg, device):
        super().__init__()
        L, H = cfg["latent"], cfg["hidden"]
#@if version == 2
        self.enc = mlp(n, L, H, SimNorm())
        self.dyn = mlp(L + m, L, H, SimNorm())
        self.rew = mlp(L + m, cfg["bins"], H)
        self.qs = nn.ModuleList([nn.Sequential(nn.Linear(L + m, H), nn.Dropout(0.01), nn.LayerNorm(H), nn.Mish(), nn.Linear(H, H),
                                               nn.LayerNorm(H), nn.Mish(), nn.Linear(H, cfg["bins"])) for _ in range(cfg["num_q"])])
        self.pi = mlp(L, 2 * m, H)
#@else
        self.enc = mlp(n, L, H)
        self.dyn = mlp(L + m, L, H)
        self.rew = mlp(L + m, 1, H)
        self.qs = nn.ModuleList([mlp(L + m, 1, H) for _ in range(2)])
        self.pi = mlp(L, m, H)
#@endif
#@if game == "cp"
        self.term = mlp(L, 1, H)              # CartPole: 종료 예측 (보상이 늘 1이라 종료를 모르면 계획이 행동을 구별하지 못함)
#@endif
        self.to(device)

    def next(self, z, a):
        za = torch.cat([z, a], -1)
        return self.dyn(za), self.rew(za)

    def q_all(self, z, a):
        za = torch.cat([z, a], -1)
        return torch.stack([q(za) for q in self.qs])

    def policy(self, z, std=0.0):
#@if version == 2
        mu, ls = self.pi(z).chunk(2, -1)
        ls = -10 + 0.5 * (2 - (-10)) * (torch.tanh(ls) + 1)
        u = mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp
#@else
        a = torch.tanh(self.pi(z))
        return (a + std * torch.randn_like(a)).clamp(-1, 1), None
#@endif


#@if version == 2
def q_value(model, z, a, two, rand=True):
    """임의의 두 Q 평균 (TD-MPC2)."""
    q = model.q_all(z, a)
    idx = np.random.choice(len(q), 2, replace=False) if rand else [0, 1]
    return (two.value(q[idx[0]]) + two.value(q[idx[1]])) / 2
#@else
def q_value(model, z, a, two=None, rand=True):
    q = model.q_all(z, a)
    return torch.min(q[0], q[1]).squeeze(-1)
#@endif


@torch.no_grad()
def estimate(model, z, acts, cfg, two):
    G, disc = 0.0, torch.ones(len(z), device=z.device)
    for t in range(acts.shape[1]):
        z, r = model.next(z, acts[:, t])
#@if version == 2
        r = two.value(r)
#@else
        r = r.squeeze(-1)
#@endif
        G = G + disc * r
#@if game == "cp"
        disc = disc * (1 - torch.sigmoid(model.term(z)).squeeze(-1))
#@endif
        disc = disc * cfg["gamma"]
    return G + disc * q_value(model, z, model.policy(z, cfg["min_std"])[0], two)


@torch.no_grad()
def plan(model, s, prev_mean, cfg, std_pi, device, m, two):
    """잠재 MPPI: 정책 궤적 N_π개 + Gaussian 표본 N개, 상위 K개를 exp(τ·값) 가중으로 평균·표준편차 갱신."""
    H, N, Np = cfg["horizon"], cfg["samples"], cfg["pi_samples"]
    z0 = model.enc(torch.as_tensor(s, device=device, dtype=torch.float32)[None])
    zp = z0.expand(Np, -1)
    pi_acts = []
    for t in range(H):
        a = model.policy(zp, std_pi)[0]
        pi_acts.append(a)
        zp = model.next(zp, a)[0]
    pi_acts = torch.stack(pi_acts, 1)
    mean = prev_mean.clone()
    std = torch.full((H, m), cfg["max_std"], device=device)
    for _ in range(cfg["iterations"]):
        acts = torch.cat([(mean + std * torch.randn(N, H, m, device=device)).clamp(-1, 1), pi_acts])
        val = estimate(model, z0.expand(len(acts), -1), acts, cfg, two).nan_to_num(0.0)
        top = val.topk(min(cfg["elites"], len(val))).indices
        ev, ea = val[top], acts[top]
        w = torch.exp(cfg["temperature"] * (ev - ev.max()))
        w = w / w.sum()
        new_mean = (w[:, None, None] * ea).sum(0)
        std = ((w[:, None, None] * (ea - new_mean) ** 2).sum(0)).sqrt().clamp(cfg["min_std"], cfg["max_std"])
        mean = cfg["momentum"] * mean + (1 - cfg["momentum"]) * new_mean
    i = torch.multinomial(w, 1)[0]
    a = (ea[i, 0] + std[0] * torch.randn(m, device=device)).clamp(-1, 1)
    return a, mean


#@if game == "cp"
def env_action(a):
    """연속 계획값 a ∈ [−1, 1] → 이산 행동 (a > 0 이면 오른쪽)."""
    return int(a[0] > 0)
#@else
def env_action(a):
    return a.astype(np.float32)
#@endif


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(samples=32, pi_samples=4, iterations=1, batch_size=32, seed_steps=300, update_every=4)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n = env.observation_space.shape[0]
    m = 1 if isinstance(env.action_space, gym.spaces.Discrete) else env.action_space.shape[0]
    two = TwoHot(cfg["bins"], -10.0, 10.0, device) if cfg.get("bins") else None
    # [PC:input] latent model (encoder, dynamics, reward, Q, policy) and target copy
    model = TOLD(n, m, cfg, device)
    target = copy.deepcopy(model)
    pi_params = list(model.pi.parameters())
    mopt = optim.Adam([p for k, p in model.named_parameters() if not k.startswith("pi.")], lr=cfg["lr"])
    popt = optim.Adam(pi_params, lr=cfg["lr"])
    # [PC:params] parameters
    H, Hs = cfg["horizon"], cfg["train_horizon"]
    Sb = np.zeros((total_steps + 1, n), np.float32)
    Ab = np.zeros((total_steps + 1, m), np.float32)
    Rb = np.zeros(total_steps + 1, np.float32)
    S2b = np.zeros((total_steps + 1, n), np.float32)
    Db = np.zeros(total_steps + 1, np.float32)
    Eb = np.zeros(total_steps + 1, np.int64)
    q_scale, ep, t0 = 1.0, 0, time.time()
    s, _ = env.reset(seed=seed)
    mean = torch.zeros(H, m, device=device)
    ret, length = 0.0, 0
    # [PC:loop] environment steps
    for step in range(total_steps):
        std_pi = max(cfg["min_std"], cfg["max_explore_std"] * (1 - step / cfg["std_decay_steps"]))
        # [PC:plan] act: random during seed steps, then latent MPPI
        if step < cfg["seed_steps"]:
            a = rng.uniform(-1, 1, m).astype(np.float32)
        else:
            at, mean = plan(model, s, mean, cfg, std_pi, device, m, two)
            a = at.cpu().numpy()
            mean = torch.cat([mean[1:], torch.zeros(1, m, device=device)])
        s2, r, terminated, truncated, _ = env.step(env_action(a))
        Sb[step], Ab[step], Rb[step], S2b[step], Db[step], Eb[step] = s, a, r, s2, float(terminated), ep
        s, ret, length = s2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step + 1, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step + 1} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, length, ep = 0.0, 0, ep + 1
            mean = torch.zeros(H, m, device=device)
        if step + 1 < cfg["seed_steps"] or step < Hs:
            continue
        if step + 1 > cfg["seed_steps"] and step % cfg.get("update_every", 1):
            continue
        n_upd = cfg["seed_steps"] if step + 1 == cfg["seed_steps"] else 1
        for _ in range(n_upd):
            # [PC:batch] sample sequences of length H_train from one episode
            idx = rng.integers(0, step - Hs + 1, cfg["batch_size"] * 2)
            idx = idx[Eb[idx] == Eb[idx + Hs - 1]][:cfg["batch_size"]]
            seq = idx[:, None] + np.arange(Hs)[None]
            f = lambda x: torch.as_tensor(x[seq], device=device).transpose(0, 1)
            bs, ba, br, bs2, bd = f(Sb), f(Ab), f(Rb), f(S2b), f(Db)
            # [PC:model_loss] latent consistency, reward and TD losses over the unrolled latent trajectory
            z = model.enc(bs[0])
            loss, zs = 0.0, []
            for t in range(Hs):
                with torch.no_grad():
                    zt = target.enc(bs2[t])
                    a2 = model.policy(zt, cfg["min_std"])[0]
#@if version == 2
                    td = br[t] + cfg["gamma"] * (1 - bd[t]) * q_value(target, zt, a2, two)
#@else
                    td = br[t] + cfg["gamma"] * (1 - bd[t]) * q_value(target, zt, a2)
#@endif
                zs.append(z.detach())
                qs = model.q_all(z, ba[t])
                z, rp = model.next(z, ba[t])
                w = cfg["rho"] ** t
#@if version == 2
                loss = loss + w * (cfg["c_cons"] * ((z - zt) ** 2).mean() + cfg["c_rew"] * two.loss(rp, br[t]).mean()
                                   + cfg["c_val"] * sum(two.loss(q, td).mean() for q in qs) / len(qs))
#@else
                loss = loss + w * (cfg["c_cons"] * ((z - zt) ** 2).mean() + cfg["c_rew"] * ((rp.squeeze(-1) - br[t]) ** 2).mean()
                                   + cfg["c_val"] * sum(((q.squeeze(-1) - td) ** 2).mean() for q in qs))
#@endif
#@if game == "cp"
                loss = loss + w * F.binary_cross_entropy_with_logits(model.term(z).squeeze(-1), bd[t])
#@endif
            mopt.zero_grad()
            (loss / Hs).backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            mopt.step()
            # [PC:pi_loss] policy loss on the detached latent states
            ploss = 0.0
            for t, zd in enumerate(zs):
                a_pi, logp = model.policy(zd, std_pi)
#@if version == 2
                q = q_value(model, zd, a_pi, two)
                q_scale = 0.99 * q_scale + 0.01 * float((torch.quantile(q, 0.95) - torch.quantile(q, 0.05)).clamp_min(1.0))
                ploss = ploss + cfg["rho"] ** t * (cfg["entropy_coef"] * logp - q / q_scale).mean()
#@else
                ploss = ploss - cfg["rho"] ** t * q_value(model, zd, a_pi).mean()
#@endif
            popt.zero_grad()
            (ploss / Hs).backward()
            popt.step()
            # [PC:target] slow target update
            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()):
                    tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
    env.close()
    rec.close()
'''

# ====================================================================== W11 World Models (Ha & Schmidhuber)
WORLDMODELS = BO_UTILS + '''

#@if game == "bo"
class VAE(nn.Module):
    """V: 84 × 84 RGB → z (Conv encoder/decoder, legacy 크기)."""

    def __init__(self, z):
        super().__init__()
        self.enc, self.dec = ConvEncoder(2 * z), ConvDecoder(z)

    def encode(self, x):
        return self.enc(x).chunk(2, -1)

    def recon_loss(self, x, xr):
        return ((xr - x) ** 2).sum((-3, -2, -1))
#@else
class VAE(nn.Module):
    """V: CartPole은 관측이 상태 4차원이라 MLP VAE (원 논문의 영상 V를 같은 역할로)."""

    def __init__(self, z):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(4, 64), nn.ELU(), nn.Linear(64, 2 * z))
        self.dec = nn.Sequential(nn.Linear(z, 64), nn.ELU(), nn.Linear(64, 4))
        self.register_buffer("mu", torch.zeros(4))
        self.register_buffer("sd", torch.ones(4))

    def set_norm(self, frames):
        """상태 차원마다 크기가 크게 달라(θ ≈ 0.05) 무작위 자료의 평균·표준편차로 정규화한 뒤 부호화한다."""
        self.mu.copy_(torch.as_tensor(frames.mean(0), dtype=torch.float32))
        self.sd.copy_(torch.as_tensor(frames.std(0) + 1e-6, dtype=torch.float32))

    def encode(self, x):
        return self.enc((x - self.mu) / self.sd).chunk(2, -1)

    def recon_loss(self, x, xr):
        return ((xr - (x - self.mu) / self.sd) ** 2).sum(-1)
#@endif

    def loss(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return (self.recon_loss(x, self.dec(z)) + torch.clamp(kl, min=CFG["kl_tolerance"] * mu.shape[-1])).mean()


class MDNRNN(nn.Module):
    """M: LSTM, 출력 = z_{t+1}의 차원별 Gaussian 혼합 (K개) + 종료 logit."""

    def __init__(self, z, n_act, hidden, K):
        super().__init__()
        self.z, self.K = z, K
        self.lstm = nn.LSTM(z + n_act, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3 * K * z + 1)

    def forward(self, z, a, state=None):
        h, state = self.lstm(torch.cat([z, a], -1), state)
        out = self.head(h)
        mix, done = out[..., :-1], out[..., -1]
        logpi, mu, ls = mix.view(*mix.shape[:-1], self.z, 3 * self.K).split(self.K, -1)
        return F.log_softmax(logpi, -1), mu, ls.clamp(-5, 3), done, h, state

    def loss(self, z, a, z_next, done):
        logpi, mu, ls, dl, _, _ = self(z, a)
        lp = logpi - 0.5 * ((z_next.unsqueeze(-1) - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)
        return -torch.logsumexp(lp, -1).sum(-1).mean() + F.binary_cross_entropy_with_logits(dl, done)


class CMAES:
    """(μ/μ_w, λ)-CMA-ES (Hansen 2016 tutorial의 기본값). 최소화."""

    def __init__(self, x0, sigma, lam, seed):
        n = len(x0)
        self.n, self.mean, self.sigma, self.lam = n, x0.astype(np.float64), sigma, lam
        self.rng = np.random.default_rng(seed)
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu, self.mueff = mu, 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self):
        d, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d, 1e-20))
        self.Y = (self.B @ (self.D[:, None] * self.rng.standard_normal((self.n, self.lam)))).T
        return self.mean + self.sigma * self.Y

    def tell(self, cost):
        order = np.argsort(cost)
        y = self.Y[order[:self.mu]]
        yw = self.w @ y
        self.mean = self.mean + self.sigma * yw
        cinv = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * cinv @ yw
        self.gen += 1
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (self.w[:, None] * y).T @ y
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


def obs_tensor(o, device):
#@if game == "bo"
    return chw(o, device)[None]
#@else
    return torch.as_tensor(o, device=device, dtype=torch.float32)[None]
#@endif


@torch.no_grad()
def run_controller(env, vae, rnn, params, cfg, device, n_act):
    """C: a = argmax(W [z, h] + b), z = V의 평균, h = M의 LSTM 은닉 상태 (실제 환경에서 1 episode)."""
    dz, dh = cfg["z_dim"], cfg["rnn_hidden"]
    W = torch.as_tensor(params[:(dz + dh) * n_act].reshape(dz + dh, n_act), device=device, dtype=torch.float32)
    b = torch.as_tensor(params[(dz + dh) * n_act:], device=device, dtype=torch.float32)
    o = reset_env(env)
    h, state = torch.zeros(1, dh, device=device), None
    ret, length = 0.0, 0
    while True:
        z = vae.encode(obs_tensor(o, device))[0]
        a = int(torch.argmax(torch.cat([z, h], -1) @ W + b))
        o, r, terminated, truncated, _ = env.step(a)
        _, _, _, _, hh, state = rnn(z[:, None], F.one_hot(torch.tensor([[a]], device=device), n_act).float(), state)
        h = hh[:, -1]
        ret, length = ret + float(r), length + 1
        if terminated or truncated:
            return ret, length, terminated, r


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(vae_steps=100, rnn_steps=100, population=4)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n_act = int(env.action_space.n)
    t0 = time.time()
    # [PC:input] V (VAE), M (MDN-RNN), C (linear controller)
    vae = VAE(cfg["z_dim"]).to(device)
    rnn = MDNRNN(cfg["z_dim"], n_act, cfg["rnn_hidden"], cfg["mixtures"]).to(device)
    # [PC:params] parameters
    random_steps = int(cfg["random_frac"] * total_steps)
    eps, step = [], 0
    # [PC:collect] random rollouts
    o = reset_env(env, seed)
    while step < random_steps:
        O, A, D = [o], [], []
        ret, length = 0.0, 0
        while True:
            a = env.action_space.sample()
            o, r, terminated, truncated, _ = env.step(a)
            O.append(o); A.append(a); D.append(float(terminated))
            ret, length, step = ret + float(r), length + 1, step + 1
            if terminated or truncated:
                break
        eps.append((np.asarray(O), np.asarray(A), np.asarray(D, np.float32)))
        rec.episode(step, ret, length, is_success(terminated, r))
        o = reset_env(env)
    frames = np.concatenate([e[0] for e in eps])
#@if game == "cp"
    vae.set_norm(frames)
#@endif
    # [PC:train_v] train V on the frames
    vopt = optim.Adam(vae.parameters(), lr=cfg["lr"])
    for k in range(cfg["vae_steps"]):
        x = obs_tensor(frames[rng.integers(0, len(frames), cfg["batch_size"])], device)[0]
        loss = vae.loss(x)
        vopt.zero_grad()
        loss.backward()
        vopt.step()
    print(f"[{name}] V trained: loss={float(loss):.3f} frames={len(frames)} ({time.time() - t0:.0f}s)", flush=True)
    # [PC:train_m] encode the rollouts, train M on (z_t, a_t) -> z_{t+1}, done
    with torch.no_grad():
        Z = [torch.cat([vae.encode(obs_tensor(e[0][i:i + 256], device)[0])[0] for i in range(0, len(e[0]), 256)]) for e in eps]
    mopt = optim.Adam(rnn.parameters(), lr=cfg["lr"])
    L = cfg["seq_len"]
    usable = [i for i, e in enumerate(eps) if len(e[1]) >= 2]
    for k in range(cfg["rnn_steps"]):
        zs, as_, zn, dn = [], [], [], []
        for i in rng.choice(usable, cfg["rnn_batch"]):
            T = len(eps[i][1])
            st = int(rng.integers(0, max(1, T - L + 1)))
            en = min(T, st + L)
            pad = L - (en - st)
            f = lambda x: F.pad(x, (0, 0, 0, pad)) if x.dim() == 2 else F.pad(x, (0, pad))
            zs.append(f(Z[i][st:en])); zn.append(f(Z[i][st + 1:en + 1]))
            as_.append(f(F.one_hot(torch.as_tensor(eps[i][1][st:en], device=device), n_act).float()))
            dn.append(f(torch.as_tensor(eps[i][2][st:en], device=device)))
        loss = rnn.loss(torch.stack(zs), torch.stack(as_), torch.stack(zn), torch.stack(dn))
        mopt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(rnn.parameters(), 1.0)
        mopt.step()
    print(f"[{name}] M trained: loss={float(loss):.3f} ({time.time() - t0:.0f}s)", flush=True)
    # [PC:cma] evolve C with CMA-ES, each candidate scored by real episodes
    dim = (cfg["z_dim"] + cfg["rnn_hidden"]) * n_act + n_act
    es = CMAES(np.zeros(dim), cfg["sigma0"], cfg["population"], seed)
    best = -np.inf
    while step < total_steps:
        cands = es.ask()
        fit = []
        for c in cands:
            r_sum = 0.0
            for _ in range(cfg["rollouts_per_candidate"]):
                ret, length, terminated, r = run_controller(env, vae, rnn, c, cfg, device, n_act)
                step += length
                rec.episode(step, ret, length, is_success(terminated, r))
                r_sum += ret
            fit.append(r_sum / cfg["rollouts_per_candidate"])
            if step >= total_steps:
                break
        if len(fit) < len(cands):
            break
        es.tell(-np.asarray(fit))
        best = max(best, max(fit))
        print(f"[{name}] generation {es.gen} mean={np.mean(fit):.2f} best={max(fit):.2f} sigma={es.sigma:.3f} step={step} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()
'''
