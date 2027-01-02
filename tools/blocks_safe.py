# -*- coding: utf-8 -*-
# WG-RL-13 rl34: 트랙 U 안전 RL — U01 CPO, U02 Lagrangian PPO (WG-RL-04, CartPole·HalfCheetah), U03 Lagrangian SAC (WG-RL-05, HalfCheetah).
# 비용 c_t: HalfCheetah = 전진 속도 > 3.2096 m/s (Safety-Gymnasium HalfCheetahVelocity와 같은 한계), CartPole = |카트 위치| > 0.5.
# 비용 한도 d = episode 비용 합 (HC 25 / 1000 step, CP 10). summary.json에 final_cost (마지막 10% episode 평균 비용)와 cost_limit 저장.
from blocks_extra import SAC_CORE

SAFE_COMMON = '''

#@if game == "hc"
VEL_LIMIT = 3.2096                                      # Safety-Gymnasium HalfCheetahVelocity 한계 (m/s)


def step_cost(env, s2, info):
    """속도 한계 위반 = 1 (HalfCheetah info['x_velocity'])."""
    return float(info.get("x_velocity", 0.0) > VEL_LIMIT)
#@else
POS_LIMIT = 0.5                                         # 카트 위치 |x| 한계 (종료 한계 2.4보다 안쪽)


def step_cost(env, s2, info):
    """카트가 |x| > 0.5 구역에 있으면 1."""
    return float(abs(s2[0]) > POS_LIMIT)
#@endif


class CostLog:
    """episode 비용 합 기록 → 마지막 10% episode 평균을 summary.json에 붙인다."""

    def __init__(self):
        self.costs = []

    def add(self, c):
        self.costs.append(float(c))

    def recent(self, k=10):
        return float(np.mean(self.costs[-k:])) if self.costs else 0.0

    def write(self, out_dir, limit, extra=None):
        k = max(1, len(self.costs) // 10)
        path = os.path.join(out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(final_cost=round(float(np.mean(self.costs[-k:])), 3) if self.costs else None,
                       first_cost=round(float(np.mean(self.costs[:k])), 3) if self.costs else None, cost_limit=limit, **(extra or {}))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
'''

ONP_SAFE = SAFE_COMMON + '''

class RunningNorm:
    """관측 정규화 (누적 평균·분산)."""

    def __init__(self, n):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x):
        b_mean, b_var, b_n = x.mean(0), x.var(0), len(x)
        d, tot = b_mean - self.mean, self.count + b_n
        self.mean = self.mean + d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d ** 2 * self.count * b_n / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


class Policy(nn.Module):
#@if game == "cp"
    """범주 정책 π(a | s)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, m))

    def dist(self, s):
        return torch.distributions.Categorical(logits=self.net(s))

    def log_prob(self, d, a):
        return d.log_prob(a.long())
#@else
    """대각 Gaussian 정책 π(a | s) (log std는 상태와 무관한 파라미터)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, m))
        self.log_std = nn.Parameter(torch.full((m,), -0.5))

    def dist(self, s):
        return torch.distributions.Normal(self.net(s), self.log_std.exp())

    def log_prob(self, d, a):
        return d.log_prob(a).sum(-1)
#@endif


def value_net(n, h):
    return nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


def gae(rew, val, last_val, done, trunc, gamma, lam):
    """GAE. done = terminated (bootstrap 안 함), trunc = 시간 절단 (그 step의 V(s')로 bootstrap: last_val 배열에 들어 있음)."""
    adv, g = np.zeros_like(rew), 0.0
    for t in reversed(range(len(rew))):
        nxt = last_val[t]
        delta = rew[t] + gamma * nxt * (1 - done[t]) - val[t]
        g = delta + gamma * lam * (1 - done[t]) * (1 - trunc[t]) * g
        adv[t] = g
    return adv, adv + val


#@if mode == "cpo"
def flat_grad(y, params, **kw):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(y, params, **kw)])


def set_flat(params, x):
    i = 0
    for p in params:
        k = p.numel()
        p.data.copy_(x[i:i + k].view_as(p))
        i += k


def conjugate_gradient(Av, b, iters=10):
    x, r = torch.zeros_like(b), b.clone()
    p, rr = r.clone(), r @ r
    for _ in range(iters):
        Ap = Av(p)
        alpha = rr / (p @ Ap + 1e-8)
        x, r = x + alpha * p, r - alpha * Ap
        rr_new = r @ r
        if rr_new < 1e-10:
            break
        p, rr = r + rr_new / rr * p, rr_new
    return x


def cpo_direction(g, b, c, Hinv, delta):
    """CPO 해 (Achiam 2017, 부록 10.2): 선형화한 목적 gᵀx, 제약 c + bᵀx <= 0, xᵀHx <= 2δ. 반환 (x, 경우 번호)."""
    eps = 1e-8
    v = Hinv(g)
    q = float(g @ v)
    if float(b @ b) < 1e-12:
        lam = np.sqrt(q / (2 * delta))
        return v / (lam + eps), 4
    w = Hinv(b)
    r, s = float(g @ w), float(b @ w)
    A, B = q - r ** 2 / s, 2 * delta - c ** 2 / s
    if c < 0 and B < 0:                                   # 제약이 신뢰 영역 안에서 늘 만족 → TRPO 한 step
        lam = np.sqrt(q / (2 * delta))
        return v / (lam + eps), 3
    if c >= 0 and B < 0:                                  # 실행 불가 → 비용만 줄이는 회복 step
        return -np.sqrt(2 * delta / (s + eps)) * w, 0
    lam_mid = r / (c if abs(c) > eps else eps)
    proj = lambda x, lo, hi: max(lo, min(hi, x))
    la, lb = ((0.0, lam_mid), (lam_mid, np.inf)) if c < 0 else ((lam_mid, np.inf), (0.0, lam_mid))
    lam_a = proj(np.sqrt(max(A, 0) / (B + eps)), *la)
    lam_b = proj(np.sqrt(q / (2 * delta)), *lb)
    f_a = -0.5 * (A / (lam_a + eps) + B * lam_a) - r * c / (s + eps)
    f_b = -0.5 * (q / (lam_b + eps) + 2 * delta * lam_b)
    lam = lam_a if f_a >= f_b else lam_b
    nu = max(0.0, lam * c - r) / (s + eps)
    return (v - nu * w) / (lam + eps), (2 if c < 0 else 1)
#@endif


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = torch.device("cpu")                           # 작은 MLP + 긴 rollout: CPU가 빠름
    if total_steps <= 2600:                                 # 스모크 축소
        cfg.update(rollout=512, epochs=2)
    env = make_env()
    env.action_space.seed(seed)
    rec, costlog = Recorder(out_dir, name, seed), CostLog()
    n = env.observation_space.shape[0]
#@if game == "cp"
    m = int(env.action_space.n)
#@else
    m = env.action_space.shape[0]
    lo, hi = env.action_space.low, env.action_space.high
#@endif
    gamma, lam_gae, d_lim, L = cfg["gamma"], cfg["gae_lambda"], cfg["cost_limit"], cfg["rollout"]
    # [PC:input] policy π_θ, reward value V_r, cost value V_c
    pi, vr, vc = Policy(n, m, cfg["hidden"]), value_net(n, cfg["hidden"]), value_net(n, cfg["hidden"])
    vopt = optim.Adam(list(vr.parameters()) + list(vc.parameters()), lr=cfg["lr_value"])
    # [PC:params] parameters
#@if mode == "ppolag"
    popt = optim.Adam(pi.parameters(), lr=cfg["lr"])
    lag = torch.tensor([cfg["lambda_init"]], requires_grad=True)
    lag_opt = optim.Adam([lag], lr=cfg["lambda_lr"])
#@else
    params = list(pi.parameters())
#@endif
    norm = RunningNorm(n)
    s, _ = env.reset(seed=seed)
    ret, cost, length, t0, step, info_line = 0.0, 0.0, 0, time.time(), 0, ""
    ep_costs_iter = []
    # [PC:loop] for each iteration
    while step < total_steps:
        # [PC:rollout] collect L steps with π_θ: (s, a, r, c, s'); episode cost J_c
        S, A, R, C, D, T, LP, NXT_R, NXT_C = [], [], [], [], [], [], [], [], []
        raw = []
        for _ in range(L):
            x = norm(s)
            raw.append(s)
            with torch.no_grad():
                dist = pi.dist(torch.as_tensor(x)[None])
                a = dist.sample()
                lp = pi.log_prob(dist, a).item()
            a = a[0].numpy()
#@if game == "cp"
            s2, r, terminated, truncated, info = env.step(int(a))
#@else
            s2, r, terminated, truncated, info = env.step(np.clip(a, lo, hi).astype(np.float32))
#@endif
            c = step_cost(env, s2, info)
            step += 1
            S.append(x), A.append(a), R.append(r), C.append(c), D.append(float(terminated)), LP.append(lp)
            T.append(float(truncated and not terminated))
            ret, cost, length = ret + float(r), cost + c, length + 1
            if truncated and not terminated:
                with torch.no_grad():
                    x2 = torch.as_tensor(norm(s2))[None]
                    NXT_R.append(vr(x2).item()), NXT_C.append(vc(x2).item())
            else:
                NXT_R.append(np.nan), NXT_C.append(np.nan)
            s = s2
            if terminated or truncated:
                rec.episode(step, ret, length, is_success(terminated, r))
                costlog.add(cost)
                ep_costs_iter.append(cost)
                print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} cost={cost:.0f} length={length} step={step}{info_line} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                s, _ = env.reset()
                ret, cost, length = 0.0, 0.0, 0
            if step >= total_steps:
                break
        norm.update(np.asarray(raw))
        S = torch.as_tensor(np.asarray(S))
        A = torch.as_tensor(np.asarray(A), dtype=torch.float32)
        LP = torch.as_tensor(np.asarray(LP), dtype=torch.float32)
        with torch.no_grad():
            vr_s, vc_s = vr(S).squeeze(-1).numpy(), vc(S).squeeze(-1).numpy()
            xl = torch.as_tensor(norm(s))[None]
            last_r, last_c = vr(xl).item(), vc(xl).item()
        D_, T_ = np.asarray(D), np.asarray(T)
        nr = np.append(vr_s[1:], last_r)
        nc = np.append(vc_s[1:], last_c)
        nr = np.where(np.isnan(NXT_R), nr, NXT_R)
        nc = np.where(np.isnan(NXT_C), nc, NXT_C)
        # [PC:advantages] GAE advantages Â_r, Â_c and targets for V_r, V_c
        adv_r, tgt_r = gae(np.asarray(R, np.float32), vr_s, nr, D_, T_, gamma, lam_gae)
        adv_c, tgt_c = gae(np.asarray(C, np.float32), vc_s, nc, D_, T_, gamma, lam_gae)
        adv_r = torch.as_tensor((adv_r - adv_r.mean()) / (adv_r.std() + 1e-8), dtype=torch.float32)
        adv_c_raw = torch.as_tensor(adv_c - adv_c.mean(), dtype=torch.float32)
        tgt_r, tgt_c = torch.as_tensor(tgt_r, dtype=torch.float32), torch.as_tensor(tgt_c, dtype=torch.float32)
        Jc = float(np.mean(ep_costs_iter)) if ep_costs_iter else costlog.recent()
        ep_costs_iter = []
#@if mode == "ppolag"
        # [PC:lagrange] dual ascent on λ: λ ← max(0, λ + α_λ (J_c − d))
        lag_loss = -lag * (Jc - d_lim)
        lag_opt.zero_grad()
        lag_loss.backward()
        lag_opt.step()
        with torch.no_grad():
            lag.clamp_(min=0.0)
        lam_v = float(lag)
        adv_c = adv_c_raw / (adv_c_raw.std() + 1e-8)
        adv = (adv_r - lam_v * adv_c) / (1 + lam_v)
        # [PC:policy_update] PPO clipped update on (Â_r − λ Â_c) / (1 + λ)
        idx = np.arange(len(S))
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for k in range(0, len(idx), cfg["minibatch"]):
                j = idx[k:k + cfg["minibatch"]]
                dist = pi.dist(S[j])
                ratio = (pi.log_prob(dist, A[j]) - LP[j]).exp()
                loss = -torch.min(ratio * adv[j], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * adv[j]).mean()
                popt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
                popt.step()
        info_line = f" lambda={lam_v:.3f}"
#@else
        # [PC:linearize] g = ∇ surrogate reward, b = ∇ surrogate cost rate, c = J_c/T − d/T, H = Fisher (KL Hessian)
        with torch.no_grad():
            old = pi.dist(S)
        dist = pi.dist(S)
        ratio = (pi.log_prob(dist, A) - LP).exp()
        surr_r = (ratio * adv_r).mean()
        surr_c = (1 - gamma) * (ratio * adv_c_raw).mean()
        g = flat_grad(surr_r, params, retain_graph=True)
        b = flat_grad(surr_c, params)
        ep_len = cfg["episode_len"]
        c = (Jc - d_lim) / ep_len

        def kl_now():
            return torch.distributions.kl_divergence(old, pi.dist(S)).sum(-1).mean() if not isinstance(old, torch.distributions.Categorical) \\
                else torch.distributions.kl_divergence(old, pi.dist(S)).mean()

        def Hv(v):
            kl = kl_now()
            gk = flat_grad(kl, params, create_graph=True)
            return flat_grad(gk @ v, params) + cfg["damping"] * v

        # [PC:solve] CPO step x = argmax gᵀx s.t. c + bᵀx <= 0, ½ xᵀHx <= δ (or recovery step when infeasible)
        Hinv = lambda v: conjugate_gradient(Hv, v, cfg["cg_iters"])
        x, case = cpo_direction(g, b, c, Hinv, cfg["max_kl"])
        # [PC:line_search] backtracking line search: KL <= δ, surrogate cost within limit, reward surrogate improves
        theta = torch.cat([p.data.reshape(-1) for p in params])
        with torch.no_grad():
            r0 = surr_r.item()
            accepted = False
            for k in range(cfg["ls_steps"]):
                set_flat(params, theta + (cfg["ls_ratio"] ** k) * x)
                dist = pi.dist(S)
                ratio = (pi.log_prob(dist, A) - LP).exp()
                dr, dc = (ratio * adv_r).mean().item() - r0, (1 - gamma) * (ratio * adv_c_raw).mean().item()
                kl = kl_now().item()
                if kl <= 1.5 * cfg["max_kl"] and (dr >= 0 or case == 0) and c + dc <= max(0.0, c) + 1e-4:
                    accepted = True
                    break
            if not accepted:
                set_flat(params, theta)
        info_line = f" cpo_case={case} accepted={int(accepted)}"
#@endif
        # [PC:value_update] fit V_r and V_c to their targets
        idx = np.arange(len(S))
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for k in range(0, len(idx), cfg["minibatch"]):
                j = idx[k:k + cfg["minibatch"]]
                vloss = F.mse_loss(vr(S[j]).squeeze(-1), tgt_r[j]) + F.mse_loss(vc(S[j]).squeeze(-1), tgt_c[j])
                vopt.zero_grad()
                vloss.backward()
                vopt.step()
    env.close()
    print(f"[{name}] final_cost={costlog.recent(max(1, len(costlog.costs) // 10)):.2f} cost_limit={d_lim}", flush=True)
    rec.close()                                                   # summary.json을 쓰고 RL_RUN_END를 찍는다
    costlog.write(out_dir, d_lim)
'''

SAC_LAG = SAFE_COMMON + SAC_CORE + '''


class CostCritic(nn.Module):
    """비용 critic Q_c(s, a) (할인 비용 합)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        return self.q(torch.cat([s, a], -1)).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec, costlog = Recorder(out_dir, name, seed), CostLog()
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    hi = env.action_space.high
    d_lim = cfg["cost_limit"]
    # [PC:input] SAC actor π_θ and reward critics Q_1, Q_2, cost critic Q_c, multiplier λ >= 0
    sac = SAC(n, m, cfg, device)
    qc = CostCritic(n, m, cfg["hidden"]).to(device)
    qc_t = copy.deepcopy(qc)
    qc_opt = optim.Adam(qc.parameters(), lr=cfg["lr"])
    lag = torch.tensor([cfg["lambda_init"]], device=device, requires_grad=True)
    lag_opt = optim.Adam([lag], lr=cfg["lambda_lr"])
    # [PC:params] parameters
    buf = Replay(n, m, total_steps + 1)
    cbuf = np.zeros(total_steps + 1, np.float32)                  # 비용은 같은 색인으로 따로 저장
    s, _ = env.reset(seed=seed)
    ret, cost, length, t0, closs = 0.0, 0.0, 0, time.time(), 0.0
    # [PC:loop] environment steps
    for step in range(1, total_steps + 1):
        # [PC:act] a ~ π_θ(· | s) (random during the warm-up); store (s, a, r, c, s')
        if step <= cfg["warmup"]:
            a = rng.uniform(-1, 1, m).astype(np.float32)
        else:
            with torch.no_grad():
                a = sac.actor(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0][0].cpu().numpy()
        s2, r, terminated, truncated, info = env.step((hi * a).astype(np.float32))
        c = step_cost(env, s2, info)
        cbuf[buf.i] = c
        buf.add(s, a, r, s2, float(terminated))
        s, ret, cost, length = s2, ret + float(r), cost + c, length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            costlog.add(cost)
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} cost={cost:.0f} step={step} critic={closs:.3f} "
                  f"lambda={lag.item():.3f} alpha={sac.log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, cost, length = 0.0, 0.0, 0
            if step > cfg["warmup"]:
                # [PC:lagrange] dual ascent on λ from recent episode costs: λ ← max(0, λ + α_λ (J_c − d))
                lag_loss = -lag * (costlog.recent(5) - d_lim) / d_lim          # rl37: 위반을 한도로 나눔 (Adam이라 크기보다 부호·일관성)
                lag_opt.zero_grad()
                lag_loss.backward()
                lag_opt.step()
                with torch.no_grad():
                    lag.clamp_(min=0.0)
        if step < cfg["batch_size"]:
            continue
        idx = rng.integers(0, buf.n, cfg["batch_size"])
        f = lambda x: torch.as_tensor(x[idx], device=device)
        bs, ba, br, bs2, bd, bc = f(buf.s), f(buf.a), f(buf.r), f(buf.s2), f(buf.d), f(cbuf)
        # [PC:critic_update] reward critics (SAC target) and cost critic: y_c = c + γ (1 − d) Q_c,targ(s', a'), a' ~ π_θ
        alpha = sac.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = sac.actor(bs2)
            q1t, q2t = sac.target(bs2, a2)
            y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            yc = bc + cfg["gamma"] * (1 - bd) * qc_t(bs2, a2)
        q1, q2 = sac.critic(bs, ba)
        closs_t = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        sac.copt.zero_grad()
        closs_t.backward()
        sac.copt.step()
        qloss = F.mse_loss(qc(bs, ba), yc)
        qc_opt.zero_grad()
        qloss.backward()
        qc_opt.step()
        closs = float(closs_t)
        if step > cfg["warmup"]:
            # [PC:actor_update] actor: minimize α log π − min Q + λ Q_c; temperature α toward the target entropy
            an, lp = sac.actor(bs)
            q1n, q2n = sac.critic(bs, an)
            lam_v = lag.detach()
            # rl37: (1+λ)로 나누지 않는다 — λ가 커지면 비용 항이 반환 항을 이길 수 있어야 함 (rl34에서 cost 580)
            aloss = (alpha * lp - torch.min(q1n, q2n) + lam_v * qc(bs, an)).mean()
            sac.aopt.zero_grad()
            aloss.backward()
            sac.aopt.step()
            al = -(sac.log_alpha * (lp.detach() - m)).mean()
            sac.alpha_opt.zero_grad()
            al.backward()
            sac.alpha_opt.step()
        # [PC:soft_update] soft target updates
        with torch.no_grad():
            for p, tp in itertools.chain(zip(sac.critic.parameters(), sac.target.parameters()), zip(qc.parameters(), qc_t.parameters())):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
    env.close()
    print(f"[{name}] final_cost={costlog.recent(max(1, len(costlog.costs) // 10)):.2f} cost_limit={d_lim} lambda={lag.item():.3f}", flush=True)
    rec.close()                                                   # summary.json을 쓰고 RL_RUN_END를 찍는다
    costlog.write(out_dir, d_lim, dict(final_lambda=round(lag.item(), 4)))
'''
