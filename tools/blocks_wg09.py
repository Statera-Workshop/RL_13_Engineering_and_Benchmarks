# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-09 오프라인 RL (J01-J09) + Decision Transformer (WG-RL-10 L06) 템플릿
"""모든 파일이 같은 고정 데이터셋 생성기를 쓴다 (같은 시드 → 같은 데이터셋 → 알고리즘끼리 공정 비교).
관문(PROCESS.md 4장): 같은 데이터셋에서 BC 기준선과 비교, 데이터 수집 정책 대비 비율.
→ 각 파일이 의사코드 밖에서 BC 기준선을 함께 학습·평가해 summary.json에 넣는다."""

OFFLINE = '''

# ======================================================================
# 고정 데이터셋 D (의사코드 D): 무작위 정책 · 규칙 정책 · 잡음 섞은 규칙 정책의 episode를 1/3씩
# ======================================================================
_env = make_env()
DISCRETE = isinstance(_env.action_space, gym.spaces.Discrete)
_env.close()
#@if game == "hc"
# 규칙 정책 = 손으로 맞춘 개방 루프 사인파 보행 (시간 t만 사용). 측정 평균 약 1,600 (시드 10-17).
GAIT_PERIOD = 12
GAIT_PHASE = np.array([4.96, 0.14, 3.87, 1.57, 5.69, 3.08], dtype=np.float32)
GAIT_AMP = np.array([0.84, 0.88, 1.00, 0.99, 0.94, 0.85], dtype=np.float32)
#@endif
#@if game == "ip"
# 규칙 정책 = 손으로 맞춘 선형 안정화 u = clip(K_rule s, ±3): 잡음 없으면 1000, 잡음 σ = 1이면 약 200~300.
RULE_GAIN = np.array([0.5, 8.0, 0.5, 1.0])
ACT_HIGH = 3.0
#@endif
#@if game == "fl"


def optimal_policy_fl(env, gamma=0.99, theta=1e-10):
    """규칙 정책 = 모델(P)로 구한 최적 정책 (value iteration)."""
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    V = np.zeros(nS)
    q = lambda s, a: sum(p * (r + gamma * (0.0 if d else V[s2])) for p, s2, r, d in P[s][a])
    while True:
        delta = 0.0
        for s in range(nS):
            v, V[s] = V[s], max(q(s, a) for a in range(nA))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            return np.array([int(np.argmax([q(s, a) for a in range(nA)])) for s in range(nS)])
#@endif


def rule_action(env, s, t):
#@if game == "mcc"
    """MountainCarContinuous: 속도 방향으로 최대 가속 (WG-RL-08 v_gt0 규칙, 평균 약 92)."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)
#@elif game == "mc"
    """MountainCar: 속도 방향으로 가속, 정지 상태면 골짜기 바닥 기준 (WG-RL-08 x_start 규칙, 평균 약 −113)."""
    x, v = float(s[0]), float(s[1])
    right = x < -np.pi / 6 if v == 0.0 else v > 0
    return 2 if right else 0
#@elif game == "fl"
    """FrozenLake: 최적 정책."""
    if not hasattr(rule_action, "pi"):
        rule_action.pi = optimal_policy_fl(env)
    return int(rule_action.pi[int(s)])
#@elif game == "ip"
    """InvertedPendulum: 선형 안정화 (카트 위치·막대 각도·속도)."""
    return np.array([np.clip(RULE_GAIN @ np.asarray(s, dtype=np.float64), -ACT_HIGH, ACT_HIGH)], dtype=np.float32)
#@else
    """HalfCheetah: 사인파 보행."""
    return np.clip(GAIT_AMP * np.sin(2 * np.pi * t / GAIT_PERIOD + GAIT_PHASE), -1, 1).astype(np.float32)
#@endif


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
#@if game == "ip"
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -ACT_HIGH, ACT_HIGH).astype(np.float32)
#@else
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -1, 1).astype(np.float32)
#@endif


def collect_dataset(n_episodes, seed, cfg):
    """의사코드 D. 반환: transition 배열 + episode별 (시작 위치, 길이, 반환, 종류)."""
    env = make_env()
    env.action_space.seed(seed + 30_000)
    rng = np.random.default_rng(seed + 30_000)
    obs, act, rew, nxt, done, eps = [], [], [], [], [], []
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + 30_000 + k)
        start, ret, t = len(obs), 0.0, 0
        while True:
            a = behavior_action(kind, env, s, t, rng, cfg)
            s2, r, terminated, truncated, _ = env.step(a)
            obs.append(s)
            act.append(a)
            rew.append(float(r))
            nxt.append(s2)
            done.append(float(terminated))
            ret += float(r)
            t += 1
            s = s2
            if terminated or truncated:
                break
        eps.append((start, t, ret, kind))
    env.close()
    data = dict(obs=np.asarray(obs), act=np.asarray(act), rew=np.asarray(rew, dtype=np.float32),
                next_obs=np.asarray(nxt), done=np.asarray(done, dtype=np.float32))
    if not DISCRETE:
        data["act"] = data["act"].astype(np.float32).reshape(len(obs), -1)
    return data, eps


# ======================================================================
# 신경망 정의 (의사코드 Input). 연속 관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1]
# ======================================================================
class DataEncoder(nn.Module):
    def __init__(self, space, data_obs):
        super().__init__()
        self.discrete_obs = isinstance(space, gym.spaces.Discrete)
        if self.discrete_obs:
            self.n = int(space.n)
            self.out_dim = self.n
        else:
            x = torch.as_tensor(data_obs, dtype=torch.float32)
            self.register_buffer("mean", x.mean(0))
            self.register_buffer("std", x.std(0) + 1e-3)
            self.out_dim = int(space.shape[0])

    def forward(self, x):
        if self.discrete_obs:
            return F.one_hot(x.long().view(-1), self.n).float()
        return (x.float() - self.mean) / self.std


def mlp(i, o, h, n_hidden=2):
    layers, d = [], i
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class QNet(nn.Module):
    """연속 행동: Q(s, a) 스칼라.  이산 행동: Q(s, ·) 벡터."""

    def __init__(self, enc, act_dim, hidden, discrete=False):
        super().__init__()
        self.enc, self.discrete = enc, discrete
        self.body = mlp(enc.out_dim + (0 if discrete else act_dim), act_dim if discrete else 1, hidden)

    def forward(self, x, a=None):
        if self.discrete:
            return self.body(self.enc(x))
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)
#@if method in ("cql", "crr", "edac", "mcq", "iql", "mopo", "combo", "mobile", "rambo", "moose", "maple", "bremen", "awac", "bear")


class GaussianActor(nn.Module):
    """tanh-Gaussian 정책 π(a|s;θ)."""

    def __init__(self, enc, act_dim, hidden):
        super().__init__()
        self.enc = enc
        self.body = mlp(enc.out_dim, 2 * act_dim, hidden)

    def dist(self, x):
        mu, log_std = self.body(self.enc(x)).chunk(2, dim=-1)
        return mu, log_std.clamp(-5, 2)

    def forward(self, x):
        """반환: (표본 a, log π(a|s), 평균 행동 tanh(μ))."""
        mu, log_std = self.dist(x)
        u = mu + log_std.exp() * torch.randn_like(mu)
        return torch.tanh(u), self._logp(mu, log_std, u), torch.tanh(mu)

    def log_prob(self, x, a):
        """데이터셋 행동 a의 log π(a|s) (|a| = 1 근처는 0.999로 자름)."""
        mu, log_std = self.dist(x)
        u = torch.atanh(a.clamp(-0.999, 0.999))
        return self._logp(mu, log_std, u)

    @staticmethod
    def _logp(mu, log_std, u):
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        return logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)      # tanh 보정
#@endif
#@if method in ("bcq", "mcq", "plas", "moose", "bear")


class VAE(nn.Module):
    """조건부 VAE G_ω(a|s): encoder (s, a) → z,  decoder (s, z) → a ∈ [-1, 1]."""

    def __init__(self, enc, act_dim, hidden, latent_dim, max_latent=None):
        super().__init__()
        self.enc, self.latent_dim, self.max_latent = enc, latent_dim, max_latent
        self.e = mlp(enc.out_dim + act_dim, 2 * latent_dim, hidden)
        self.d = mlp(enc.out_dim + latent_dim, act_dim, hidden)

    def forward(self, x, a):
        h = self.enc(x)
        mean, log_std = self.e(torch.cat([h, a], -1)).chunk(2, -1)
        log_std = log_std.clamp(-4, 15)
        z = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(self.d(torch.cat([h, z], -1))), mean, log_std

    def decode(self, x, z=None):
        h = self.enc(x)
        if z is None:
            z = torch.randn(h.shape[0], self.latent_dim, device=h.device).clamp(-0.5, 0.5)
        return torch.tanh(self.d(torch.cat([h, z], -1)))

    def loss(self, x, a):
        recon, mean, log_std = self(x, a)
        kl = -0.5 * (1 + 2 * log_std - mean ** 2 - (2 * log_std).exp()).sum(-1).mean()
        return F.mse_loss(recon, a) + 0.5 * kl
#@endif
#@if method == "bcq"


class Perturb(nn.Module):
    """ξ_θ(s, a, Φ): a + Φ tanh(f(s, a)), [-1, 1]로 자름."""

    def __init__(self, enc, act_dim, hidden, phi):
        super().__init__()
        self.enc, self.phi = enc, phi
        self.body = mlp(enc.out_dim + act_dim, act_dim, hidden)

    def forward(self, x, a):
        return (a + self.phi * torch.tanh(self.body(torch.cat([self.enc(x), a], -1)))).clamp(-1, 1)
#@endif
#@if method in ("plas", "prdc", "td3bc")


class DetActor(nn.Module):
    """결정적 출력 tanh(f(s)) × scale (PLAS: 잠재 z, PRDC: 행동)."""

    def __init__(self, enc, out_dim, hidden, scale=1.0):
        super().__init__()
        self.enc, self.scale = enc, scale
        self.body = mlp(enc.out_dim, out_dim, hidden)

    def forward(self, x):
        return self.scale * torch.tanh(self.body(self.enc(x)))
#@endif
#@if method == "dt"


class DecisionTransformer(nn.Module):
    """토큰 (R̂_t, s_t, a_t)를 차례로 넣는 GPT식 인과 Transformer. 행동은 상태 토큰의 출력에서 예측."""

    def __init__(self, enc, act_dim, d_model, n_layer, n_head, max_len, discrete):
        super().__init__()
        self.enc, self.discrete, self.act_dim, self.n_head = enc, discrete, act_dim, n_head
        self.emb_t = nn.Embedding(max_len + 1, d_model)
        self.emb_r = nn.Linear(1, d_model)
        self.emb_s = nn.Linear(enc.out_dim, d_model)
        self.emb_a = nn.Embedding(act_dim, d_model) if discrete else nn.Linear(act_dim, d_model)
        self.ln = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, rtg, obs, act, ts, pad):
        """rtg (B,K,1), obs (B,K,...), act (B,K[,A]), ts (B,K), pad (B,K) True = 빈 칸. 반환: (B,K,A)."""
        B, K = ts.shape
        e_t = self.emb_t(ts)
        e_s = self.emb_s(self.enc(obs.reshape(B * K, *obs.shape[2:])).view(B, K, -1)) + e_t
        e_r = self.emb_r(rtg) + e_t
        e_a = (self.emb_a(act.long()) if self.discrete else self.emb_a(act)) + e_t
        x = self.ln(torch.stack([e_r, e_s, e_a], dim=2).reshape(B, 3 * K, -1))
        L = 3 * K
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        blocked = causal[None] | pad.repeat_interleave(3, dim=1)[:, None, :]          # 빈 칸 key는 가림
        blocked = blocked & ~torch.eye(L, dtype=torch.bool, device=x.device)[None]     # 자기 자신은 허용 (NaN 방지)
        h = self.tf(x, mask=blocked.repeat_interleave(self.n_head, dim=0))
        out = self.head(h.reshape(B, K, 3, -1)[:, :, 1])
        return out if self.discrete else torch.tanh(out)
#@endif
#@if method in ("tt", "diffuser", "dd")


def seq_index(eps, L):
    """episode 안에서 길이 L인 구간의 시작 위치 (episode를 넘지 않음)."""
    return np.concatenate([np.arange(st, st + ln - L + 1) for st, ln, _, _ in eps if ln >= L]).astype(np.int64)


def discounted_rtg(rew, eps, gamma):
    """할인 반환-to-go Σ_k γ^k r_{t+k} (episode 끝까지)."""
    out = np.zeros_like(rew)
    for st, ln, _, _ in eps:
        acc = 0.0
        for t in reversed(range(st, st + ln)):
            acc = rew[t] + gamma * acc
            out[t] = acc
    return out
#@endif
#@if method in ("diffuser", "dd")


def time_emb(t, dim):
    half = dim // 2
    f = torch.exp(-np.log(10_000) * torch.arange(half, device=t.device) / half)
    x = t.float()[:, None] * f[None]
    return torch.cat([x.sin(), x.cos()], -1)


class ResBlock1D(nn.Module):
    def __init__(self, i, o, e):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(i, o, 5, padding=2), nn.Conv1d(o, o, 5, padding=2)
        self.n1, self.n2 = nn.GroupNorm(8, o), nn.GroupNorm(8, o)
        self.e = nn.Linear(e, o)
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = F.mish(self.n1(self.c1(x))) + self.e(e)[:, :, None]
        return F.mish(self.n2(self.c2(h))) + self.skip(x)


class TemporalUNet(nn.Module):
    """시간축 1D U-Net (Janner 2022): 입력 (B, H, C) → 같은 모양. 조건 = 확산 시각 (+ 반환, Decision Diffuser)."""

    def __init__(self, C, base, cond_dim=0):
        super().__init__()
        e = base * 4
        self.emb = nn.Sequential(nn.Linear(base, e), nn.Mish(), nn.Linear(e, e))
        self.cond = nn.Sequential(nn.Linear(cond_dim, e), nn.Mish(), nn.Linear(e, e)) if cond_dim else None
        self.base = base
        self.d1, self.d2 = ResBlock1D(C, base, e), ResBlock1D(base, 2 * base, e)
        self.mid = ResBlock1D(2 * base, 2 * base, e)
        self.u2, self.u1 = ResBlock1D(4 * base, base, e), ResBlock1D(2 * base, base, e)
        self.down, self.up = nn.Conv1d(base, base, 3, 2, 1), nn.ConvTranspose1d(base, base, 4, 2, 1)
        self.out = nn.Conv1d(base, C, 1)

    def forward(self, x, t, cond=None):
        e = self.emb(time_emb(t, self.base))
        if self.cond is not None and cond is not None:
            e = e + self.cond(cond)
        x = x.transpose(1, 2)
        h1 = self.d1(x, e)
        h2 = self.d2(self.down(h1), e)
        m = self.mid(h2, e)
        u = self.up(self.u2(torch.cat([m, h2], 1), e))
        u = self.u1(torch.cat([u, h1], 1), e)
        return self.out(u).transpose(1, 2)


class DDPM:
    """이산 시각 DDPM (cosine β, ε 예측). 조건 상태(맨 앞 상태)는 매 단계 덮어쓴다(inpainting)."""

    def __init__(self, n_steps, device):
        s = 0.008
        x = torch.linspace(0, n_steps, n_steps + 1, device=device)
        ac = torch.cos(((x / n_steps) + s) / (1 + s) * np.pi * 0.5) ** 2
        ac = ac / ac[0]
        self.beta = (1 - ac[1:] / ac[:-1]).clamp(1e-4, 0.999)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)
        self.T = n_steps

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def step(self, x, t, eps_hat):
        """p(x_{t−1} | x_t): 평균 + (t > 0이면) 잡음."""
        a, ab, b = self.alpha[t], self.abar[t], self.beta[t]
        mean = (x - b / (1 - ab).sqrt() * eps_hat) / a.sqrt()
        return mean + (b.sqrt() * torch.randn_like(x) if t > 0 else 0.0)
#@endif
#@if method == "diffuser"


class TrajValue(nn.Module):
    """잡음 낀 궤적 (B, H, C)와 확산 시각 → 할인 반환-to-go 추정 (guidance용)."""

    def __init__(self, C, H, base):
        super().__init__()
        self.base = base
        self.net = nn.Sequential(nn.Conv1d(C, base, 5, padding=2), nn.Mish(), nn.Conv1d(base, base, 5, 2, 2), nn.Mish(),
                                 nn.Conv1d(base, base, 5, 2, 2), nn.Mish(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(base * ((H + 3) // 4) + base, 256), nn.Mish(), nn.Linear(256, 1))

    def forward(self, x, t):
        return self.head(torch.cat([self.net(x.transpose(1, 2)), time_emb(t, self.base)], -1)).squeeze(-1)
#@endif
#@if method == "tt"


class Discretizer:
    """차원마다 따로 분위수 bin V개 (Janner 2021의 quantile 방식). 복원은 bin 안 자료의 평균."""

    def __init__(self, X, V):
        self.V = V
        qs = np.linspace(0, 1, V + 1)
        self.edges = np.quantile(X, qs, axis=0)                              # (V + 1, D)
        idx = self.encode(X)
        self.centers = np.stack([np.array([X[idx[:, d] == v, d].mean() if np.any(idx[:, d] == v)
                                           else 0.5 * (self.edges[v, d] + self.edges[v + 1, d]) for v in range(V)])
                                 for d in range(X.shape[1])], 1)             # (V, D)

    def encode(self, X):
        return np.stack([np.clip(np.searchsorted(self.edges[1:-1, d], X[:, d], side="right"), 0, self.V - 1)
                         for d in range(X.shape[1])], 1)


class TrajGPT(nn.Module):
    """토큰 = (s_1 … s_n, a_1 … a_m, r, R) 차원별 bin. 차원마다 다른 임베딩 범위, 출력은 다음 토큰의 bin V개."""

    def __init__(self, D, V, L, d_model, n_layer, n_head):
        super().__init__()
        self.D, self.V = D, V
        self.tok = nn.Embedding(D * V, d_model)
        self.pos = nn.Embedding(L * D, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, V)

    def forward(self, tokens):
        """tokens (B, K) bin 번호, 위치 k의 차원 = k mod D. 반환 (B, K, V) = 위치 k + 1의 bin logits."""
        K = tokens.shape[1]
        dim = torch.arange(K, device=tokens.device) % self.D
        x = self.tok(tokens + dim * self.V) + self.pos(torch.arange(K, device=tokens.device))
        mask = torch.triu(torch.full((K, K), float("-inf"), device=tokens.device), 1)
        return self.head(self.ln(self.tf(x, mask=mask)))
#@endif


#@if method in ("mopo", "combo", "mobile", "rambo", "moose", "maple", "bremen")


class Ensemble(nn.Module):
    """확률적 동역학 앙상블 (s, a) → N(Δs, r): 멤버 N개를 batched 행렬곱으로 한 번에 계산. 출력은 정규화 공간."""

    def __init__(self, enc, obs_dim, act_dim, hidden, n, data):
        super().__init__()
        self.enc, self.n = enc, n
        dims = [enc.out_dim + act_dim, hidden, hidden, hidden, 2 * (obs_dim + 1)]
        self.W = nn.ParameterList([nn.Parameter(torch.randn(n, i, o) / np.sqrt(i)) for i, o in zip(dims[:-1], dims[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, o)) for o in dims[1:]])
        self.max_lv = nn.Parameter(torch.full((1, 1, obs_dim + 1), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, obs_dim + 1), -10.0))
        tgt = torch.cat([data["next_obs"] - data["obs"], data["rew"].unsqueeze(-1)], -1)
        self.register_buffer("t_mean", tgt.mean(0))
        self.register_buffer("t_std", tgt.std(0) + 1e-6)

    def forward(self, x, a):
        h = torch.cat([self.enc(x), a], -1)
        if h.dim() == 2:
            h = h.unsqueeze(0).expand(self.n, -1, -1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if i < len(self.W) - 1:
                h = F.silu(h)
        mean, lv = h.chunk(2, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        return mean, self.min_lv + F.softplus(lv - self.min_lv)

    def target(self, x, a, x2, r):
        return (torch.cat([x2 - x, r.unsqueeze(-1)], -1) - self.t_mean) / self.t_std

    def nll(self, x, a, x2, r):
        """Gaussian 음의 로그우도 (멤버마다 다른 minibatch: x는 (N, B, obs))."""
        mean, lv = self(x, a)
        return (((mean - self.target(x, a, x2, r)) ** 2) * torch.exp(-lv) + lv).mean() + 0.01 * (self.max_lv.sum() - self.min_lv.sum())

#@if method in ("maple", "bremen")
    def sample(self, x, a, idx=None):
        """멤버 하나로 다음 상태·보상 표본 (idx가 없으면 무작위). 반환: s', r, 멤버 번호, 멤버별 평균·표준편차(원래 단위)."""
        mean, lv = self(x, a)
        std = (0.5 * lv).exp()
        if idx is None:
            idx = torch.randint(0, self.n, (x.shape[0],), device=x.device)
#@else
    def sample(self, x, a):
        """무작위 멤버 하나로 다음 상태·보상 표본. 반환: s', r, 멤버 번호, 멤버별 평균·표준편차(원래 단위)."""
        mean, lv = self(x, a)
        std = (0.5 * lv).exp()
        idx = torch.randint(0, self.n, (x.shape[0],), device=x.device)
#@endif
        ar = torch.arange(x.shape[0], device=x.device)
        z = mean[idx, ar] + std[idx, ar] * torch.randn_like(mean[0])
        out = z * self.t_std + self.t_mean
        return x + out[:, :-1], out[:, -1], idx, mean * self.t_std + self.t_mean, std * self.t_std


#@if method == "maple"
class CtxEncoder(nn.Module):
    """MAPLE 입력 [s, 문맥]: 상태는 데이터셋 정규화, 문맥(최근 k개 전이)은 MLP로 z(차원 z_dim)."""

    def __init__(self, base, ctx_dim, z_dim, hidden):
        super().__init__()
        self.base, self.obs_dim = base, base.out_dim
        self.f = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.ReLU(), nn.Linear(hidden, z_dim), nn.Tanh())
        self.out_dim = base.out_dim + z_dim

    def forward(self, x):
        return torch.cat([self.base(x[..., :self.obs_dim]), self.f(x[..., self.obs_dim:])], -1)


def transition_feature(s, a, r, s2):
    return torch.cat([s, a, r.unsqueeze(-1), s2 - s], -1)


#@endif
class TensorBuffer:
    """모델 rollout 버퍼 D_model (GPU 텐서 원형 버퍼)."""

    def __init__(self, cap, obs_dim, act_dim, device):
        self.cap, self.n, self.i = cap, 0, 0
        self.d = dict(s=torch.zeros(cap, obs_dim, device=device), a=torch.zeros(cap, act_dim, device=device),
                      r=torch.zeros(cap, device=device), s2=torch.zeros(cap, obs_dim, device=device), d=torch.zeros(cap, device=device))

    def add(self, **kw):
        k = len(kw["r"])
        idx = (self.i + torch.arange(k, device=kw["r"].device)) % self.cap
        for key, v in kw.items():
            self.d[key][idx] = v
        self.i, self.n = (self.i + k) % self.cap, min(self.n + k, self.cap)

    def sample(self, k):
        i = torch.randint(0, self.n, (k,), device=self.d["r"].device)
        return tuple(self.d[key][i] for key in ("s", "a", "r", "s2", "d"))


def model_reward(x, u, x2, r_pred):
#@if game == "mcc"
    """MountainCarContinuous: 보상 식이 알려져 있으므로(목표 도달 +100, 행동 비용 0.1 a²) 그 식을 쓴다.
    학습한 보상은 드문 +100을 맞추지 못해 rollout이 행동 비용만 보게 된다(작업 공간 점검에서 확인)."""
    return 100.0 * model_done(x2) - 0.1 * (u ** 2).sum(-1)
#@else
    """학습한 보상 (평균 예측의 표본)."""
    return r_pred
#@endif


def model_done(s2):
    """종료 함수는 알려진 것으로 둔다 (MBPO·MOPO와 같음)."""
#@if game == "mcc"
    return ((s2[:, 0] >= 0.45) & (s2[:, 1] >= 0)).float()
#@else
    return torch.zeros(len(s2), device=s2.device)
#@endif
#@endif


class OfflineRecorder(Recorder):
    """summary.json에 관문 값(데이터 수집 정책·BC 기준선·정규화 점수)을 더한다."""
    extra = {}

    def close(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().close()
        path = os.path.join(self.out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(self.extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("[offline] " + ", ".join(f"{k}={v}" for k, v in self.extra.items()), flush=True)
        print(buf.getvalue(), end="", flush=True)


# ======================================================================
# train(): 의사코드 순서 (예산 total_steps = gradient step 수, 환경 step이 아님)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:                                     # 의사코드 밖: smoke 등 짧은 실행은 데이터·평가를 줄인다
        cfg.update(data_episodes=6, eval_runs=2, eval_episodes=1, bc_steps=200, vae_steps=200, eval_interval=1000)
        print("[quick] small budget: dataset, BC baseline and evaluation are reduced", flush=True)
#@if method == "bremen"
    if quick:
        cfg.update(model_steps=200, rollout_batch=20, horizon=20, bc_init_steps=200, eval_interval=3)
#@endif
#@if method == "lqrflm"
    if quick:
        cfg.update(horizon=100, eval_interval=10)
#@endif
#@if method in ("mopo", "combo", "mobile", "rambo", "moose", "maple")
    if quick:
        cfg.update(model_steps=200, rollout_batch=200, rollout_freq=500, adv_freq=500, adv_steps=5)
#@endif
#@if method == "bear"
    if quick:
        cfg.update(n_sample=4)
#@endif
#@if method == "tt"
    if quick:
        cfg.update(beam=2, plan_horizon=1, eval_interval=total_steps, n_layer=1, seq_len=4, d_model=64)
#@elif method in ("diffuser", "dd")
    if quick:
        cfg.update(diffusion_steps=5, candidates=2, eval_interval=total_steps, unet_base=16)
#@endif
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = OfflineRecorder(out_dir, name, seed)
    B, gamma, tau = cfg["batch_size"], cfg["gamma"], cfg.get("tau", 0.005)
    act_dim = int(env.action_space.n) if DISCRETE else int(env.action_space.shape[0])

    # [PC:data] fixed dataset D
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    N = len(data["rew"])
    kind_ret = [float(np.mean([e[2] for e in eps if e[3] == k])) for k in range(3)]
    print(f"[data] transitions={N} episodes={len(eps)} return random={kind_ret[0]:.2f} rule={kind_ret[1]:.2f} "
          f"noisy={kind_ret[2]:.2f} mean={np.mean([e[2] for e in eps]):.2f}", flush=True)
    T = {k: to_t(v, device, torch.long if (k == "act" and DISCRETE) or (k in ("obs", "next_obs") and v.dtype.kind == "i")
                 else torch.float32) for k, v in data.items()}

    def batch(n=B):
        i = torch.as_tensor(rng.integers(0, N, size=n), device=device)
        return T["obs"][i], T["act"][i], T["rew"][i], T["next_obs"][i], T["done"][i]

    def soft(net, targ):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def copy_of(net):
        import copy
        t = copy.deepcopy(net)
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    enc = DataEncoder(env.observation_space, data["obs"]).to(device)
    H = cfg["hidden"]
#@if method == "bcq"
    # [PC:input] VAE, perturbation, twin critics
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    actor = Perturb(enc, act_dim, H, cfg["phi"]).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr"])
    n_s, lam = cfg["n_sample"], cfg["lambda_q"]

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device).repeat(n_s, 1)
        a = actor(x, vae.decode(x))
        return a[q1(x, a).argmax()].cpu().numpy()
#@elif method == "dbcq"
    # [PC:input] Q-network and behavior classifier
    q = QNet(enc, act_dim, H, discrete=True).to(device)
    imt = QNet(enc, act_dim, H, discrete=True).to(device)
    # [PC:target] target network
    q_t = copy_of(q)
    # [PC:params] parameters
    opt_q = optim.Adam(q.parameters(), lr=cfg["lr"])
    opt_i = optim.Adam(imt.parameters(), lr=cfg["lr"])

    def allowed_argmax(qv, logits):
        p = logits.softmax(-1)
        ok = p / p.max(-1, keepdim=True).values > cfg["bcq_threshold"]
        return qv.masked_fill(~ok, -1e9).argmax(-1)

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device)
        return int(allowed_argmax(q(x), imt(x))[0])
#@elif method == "crr"
    # [PC:input] tanh-Gaussian policy and critic
    actor = GaussianActor(enc, act_dim, H).to(device)
    qn = QNet(enc, act_dim, H).to(device)
    # [PC:target] target critic
    q_t = copy_of(qn)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qn.parameters(), lr=cfg["lr_critic"])
    m = cfg["n_sample"]

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method == "td3bc"
    # [PC:input] deterministic actor and twin critics
    actor = DetActor(enc, act_dim, H).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr_critic"])

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[0].cpu().numpy()
#@elif method == "awac"
    # [PC:input] tanh-Gaussian policy and twin critics
    actor = GaussianActor(enc, act_dim, H).to(device)
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    m = cfg["n_sample"]

    def q_min(nets, x, a):
        return torch.min(nets[0](x, a), nets[1](x, a))

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method == "bear"
    # [PC:input] tanh-Gaussian policy, critic ensemble, behavior VAE
    actor = GaussianActor(enc, act_dim, H).to(device)
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(cfg["n_critics"])]).to(device)
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
    log_lag = torch.zeros(1, device=device, requires_grad=True)
    opt_l = optim.Adam([log_lag], lr=1e-3)
    n = cfg["n_sample"]

    def q_all(nets, x, a):
        return torch.stack([qn(x, a) for qn in nets])

    def mmd(x, y, sigma):
        """Gaussian 커널 MMD² (x, y: (B, n, A))."""
        k = lambda a, b: torch.exp(-((a.unsqueeze(2) - b.unsqueeze(1)) ** 2).sum(-1) / (2 * sigma ** 2)).mean((1, 2))
        return (k(x, x) + k(y, y) - 2 * k(x, y)).clamp_min(1e-6).sqrt()

    @torch.no_grad()
    def policy(s):
        """정책 표본 n개 중 Q가 가장 큰 것 (BEAR 평가 방식)."""
        x = to_t([s], device).repeat(n, 1)
        a = actor(x)[0]
        return a[q_all(qs, x, a).mean(0).argmax()].cpu().numpy()
#@elif method in ("cql", "edac", "mcq")
#@if method == "edac"
    # [PC:input] tanh-Gaussian policy and an ensemble of N critics
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(cfg["n_critics"])]).to(device)
#@else
    # [PC:input] tanh-Gaussian policy and twin critics
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
#@endif
    actor = GaussianActor(enc, act_dim, H).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_al = optim.Adam([log_alpha], lr=cfg["lr_actor"])
    h_target = -float(act_dim)
#@if method == "mcq"
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
#@endif

    def q_all(nets, x, a):
        return torch.stack([qn(x, a) for qn in nets])          # (n_critics, B)

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method in ("mopo", "combo", "mobile", "rambo", "moose", "maple")
#@if method == "maple"
    # [PC:input] context policy, context critics, dynamics ensemble
    k_ctx = cfg["ctx_len"]
    F_dim = 2 * enc.out_dim + act_dim + 1
    feat = transition_feature(T["obs"], T["act"], T["rew"], T["next_obs"])
    ep_first = torch.as_tensor(np.concatenate([[e[0]] * e[1] for e in eps]), device=device)
    ar_n = torch.arange(N, device=device)
    hist = []
    for j in range(k_ctx, 0, -1):                 # 문맥 = 같은 episode 안의 직전 k개 전이 (모자라면 0)
        src = ar_n - j
        hist.append(torch.where((src >= ep_first).unsqueeze(-1), feat[src.clamp(min=0)], torch.zeros_like(feat)))
    ctx = torch.cat(hist, -1)
    ctx2 = torch.cat([ctx[:, F_dim:], feat], -1)
    T["obs_full"], T["next_full"] = torch.cat([T["obs"], ctx], -1), torch.cat([T["next_obs"], ctx2], -1)
    actor = GaussianActor(CtxEncoder(enc, k_ctx * F_dim, cfg["z_dim"], 64), act_dim, H).to(device)
    qs = nn.ModuleList([QNet(CtxEncoder(enc, k_ctx * F_dim, cfg["z_dim"], 64), act_dim, H) for _ in range(2)]).to(device)
#@else
    # [PC:input] policy, twin critics, dynamics ensemble
    actor = GaussianActor(enc, act_dim, H).to(device)
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
#@endif
    model = Ensemble(enc, enc.out_dim, act_dim, cfg["model_hidden"], cfg["model_n"], T).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    opt_m = optim.Adam(model.parameters(), lr=cfg["lr_model"], weight_decay=1e-5)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_al = optim.Adam([log_alpha], lr=cfg["lr_actor"])
    h_target = -float(act_dim)
    lam = cfg["penalty"]
#@if method == "moose"
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
#@endif

    def q_all(nets, x, a):
        return torch.stack([qn(x, a) for qn in nets])
#@if method == "maple"

    def make_ctx_policy():
        """실제 환경에서도 직전 k개 전이로 문맥을 만든다 (상태를 가진 정책)."""
        st = dict(c=torch.zeros(1, k_ctx * F_dim, device=device), s=None, a=None)

        @torch.no_grad()
        def act(s, r_prev=None):
            x = to_t([s], device)
            if st["s"] is not None:
                f = transition_feature(st["s"], st["a"], torch.tensor([float(r_prev)], device=device), x)
                st["c"] = torch.cat([st["c"][:, F_dim:], f], -1)
            a = actor(torch.cat([x, st["c"]], -1))[2]
            st["s"], st["a"] = x, a
            return a[0].cpu().numpy()
        return act
#@else

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@endif
#@elif method == "bremen"
    # [PC:input] Gaussian policy, value network, dynamics ensemble
    actor = GaussianActor(enc, act_dim, H).to(device)
    vnet = QNet(enc, 0, H).to(device)
    model = Ensemble(enc, enc.out_dim, act_dim, cfg["model_hidden"], cfg["model_n"], T).to(device)
    # [PC:params] parameters
    opt_m = optim.Adam(model.parameters(), lr=cfg["lr_model"], weight_decay=1e-5)
    opt_b = optim.Adam(actor.parameters(), lr=1e-3)
    opt_v = optim.Adam(vnet.parameters(), lr=cfg["vf_lr"])
    pparams = list(actor.body.parameters())
    spi = cfg["rollout_batch"] * cfg["horizon"]          # 반복마다 상상 표본 수
    no_act = torch.zeros(spi + cfg["rollout_batch"], 0, device=device)

    def flat_grad(y, create_graph=False):
        return torch.cat([g.reshape(-1) for g in torch.autograd.grad(y, pparams, create_graph=create_graph)])

    def kl_to(x, mu_o, ls_o):
        mu, ls = actor.dist(x)
        return (ls - ls_o + ((2 * ls_o).exp() + (mu_o - mu) ** 2) / (2 * (2 * ls).exp()) - 0.5).sum(-1).mean()

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method == "lqrflm"
    # [PC:input] time-varying linear-Gaussian controller, local linear dynamics
    HZ, n, m = cfg["horizon"], enc.out_dim, act_dim
    lo, hi = env.action_space.low.astype(np.float64), env.action_space.high.astype(np.float64)
    X, U, X2 = (data[k].astype(np.float64).reshape(N, -1) for k in ("obs", "act", "next_obs"))
    Zd = np.hstack([X, U])                                   # (x, u) of every transition
    ZX = np.hstack([Zd, X2])                                 # (x, u, x')
    X0 = np.asarray([data["obs"][e[0]] for e in eps], dtype=np.float64)    # episode start states
    zs = Zd.std(0) + 1e-6
    # [PC:params] parameters (known quadratic cost made from the reward)
#@if game == "ip"
    XG, QD, RU = np.zeros(4), np.array([0.1, 10.0, 0.01, 0.1]), 0.01    # 막대 수직·카트 가운데, 작은 힘
#@else
    XG, QD, RU = np.array([0.45, 0.0]), np.array([1.0, 0.0]), 0.1          # 목표 위치까지 거리, 보상의 −0.1 u²
#@endif
    Cl = np.zeros((n + m, n + m))
    Cl[:n, :n], Cl[n:, n:] = np.diag(QD), RU * np.eye(m)
    cl = np.concatenate([-np.diag(QD) @ XG, np.zeros(m)])   # l = ½ (x − x_g)ᵀ Q (x − x_g) + ½ R u² (상수 제외)

    def cond(mu, S):
        """(x, u, x')의 Gaussian에서 x' | (x, u) = N(F z + f, Σ)."""
        d = n + m
        Fm = np.linalg.solve(S[:d, :d] + 1e-8 * np.eye(d), S[d:, :d].T).T
        Sg = S[d:, d:] - Fm @ S[:d, :d] @ Fm.T
        return Fm, mu[d:] - Fm @ mu[:d], 0.5 * (Sg + Sg.T) + 1e-8 * np.eye(n)

    def fit_local(mz, Cz):
        """t마다 D의 표본을 궤적 분포 p(x_t, u_t)의 밀도로 가중하고, 전역 prior와 섞어 조건부를 구한다."""
        Fs, fs, Ss, ne_min = [], [], [], np.inf
        for t in range(HZ):
            Ci = np.linalg.inv(Cz[t] + np.diag((cfg["local_width"] * zs) ** 2))
            dz = Zd - mz[t]
            lw = -0.5 * np.einsum("ij,jk,ik->i", dz, Ci, dz)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            ne = 1.0 / float((w ** 2).sum())                  # 유효 표본 수
            mu_e = w @ ZX
            dd = ZX - mu_e
            S_e = (dd * w[:, None]).T @ dd
            n0 = cfg["prior_n0"]
            mu = (ne * mu_e + n0 * mu0) / (ne + n0)
            S = (ne * S_e + n0 * S0 + ne * n0 / (ne + n0) * np.outer(mu_e - mu0, mu_e - mu0)) / (ne + n0)
            Fm, fv, Sg = cond(mu, S)
            Fs.append(Fm)
            fs.append(fv)
            Ss.append(Sg)
            ne_min = min(ne_min, ne)
        return (np.array(Fs), np.array(fs), np.array(Ss)), ne_min

    def forward(ctl, dyn):
        """제어기 + 지역 모델 → p(x_t, u_t)의 평균·공분산 (t < T)."""
        Kc, kc, Sc = ctl
        Fm, fv, Sd = dyn
        mx, Sx = X0.mean(0), np.atleast_2d(np.cov(X0.T)) + 1e-6 * np.eye(n)
        mz, Cz = np.zeros((HZ, n + m)), np.zeros((HZ, n + m, n + m))
        for t in range(HZ):
            Sxu = Sx @ Kc[t].T
            mz[t] = np.concatenate([mx, Kc[t] @ mx + kc[t]])
            Cz[t] = np.block([[Sx, Sxu], [Sxu.T, Kc[t] @ Sx @ Kc[t].T + Sc[t]]])
            mx = Fm[t] @ mz[t] + fv[t]
            Sx = Fm[t] @ Cz[t] @ Fm[t].T + Sd[t]
            Sx = 0.5 * (Sx + Sx.T)
        return mz, Cz

    def backward(eta, dyn):
        """비용 l / η − log p_β(u | x)의 최대 엔트로피 LQR. 반환: (K_t, k_t, Σ_t)."""
        Kb, kb, Sb = beh
        Fm, fv, _ = dyn
        Kc, kc, Sc = np.zeros((HZ, m, n)), np.zeros((HZ, m)), np.zeros((HZ, m, m))
        Vxx, vx = np.zeros((n, n)), np.zeros(n)
        for t in reversed(range(HZ)):
            Pi = np.linalg.inv(Sb[t])
            C = Cl / eta + np.block([[Kb[t].T @ Pi @ Kb[t], -Kb[t].T @ Pi], [-Pi @ Kb[t], Pi]])
            c = cl / eta + np.concatenate([Kb[t].T @ Pi @ kb[t], -Pi @ kb[t]])
            Qzz = C + Fm[t].T @ Vxx @ Fm[t]
            qz = c + Fm[t].T @ (Vxx @ fv[t] + vx)
            Quu = 0.5 * (Qzz[n:, n:] + Qzz[n:, n:].T)
            Qi = np.linalg.inv(Quu)
            Kc[t], kc[t], Sc[t] = -Qi @ Qzz[n:, :n], -Qi @ qz[n:], Qi
            Vxx = Qzz[:n, :n] + Qzz[n:, :n].T @ Kc[t]
            Vxx = 0.5 * (Vxx + Vxx.T)
            vx = qz[:n] + Qzz[n:, :n].T @ kc[t]
        return Kc, kc, Sc

    def kl_to_beh(ctl, mz, Cz):
        """Σ_t E_x[KL(p(u | x) ‖ p_β(u | x))], x ~ p(x_t)."""
        Kc, kc, Sc = ctl
        Kb, kb, Sb = beh
        tot = 0.0
        for t in range(HZ):
            Pi, mx = np.linalg.inv(Sb[t]), mz[t][:n]
            dK, dk = Kc[t] - Kb[t], (Kc[t] - Kb[t]) @ mx + kc[t] - kb[t]
            tot += 0.5 * (np.trace(Pi @ Sc[t]) + dk @ Pi @ dk + np.trace(dK.T @ Pi @ dK @ Cz[t][:n, :n]) - m
                          + np.linalg.slogdet(Sb[t])[1] - np.linalg.slogdet(Sc[t])[1])
        return tot

    def make_lqr_policy():
        """평균 제어기 u_t = K_t x_t + k_t (t ≥ T는 마지막 이득)."""
        step = [0]

        def pol(s):
            j = min(step[0], HZ - 1)
            step[0] += 1
            return np.clip(ctrl[0][j] @ np.asarray(s, dtype=np.float64) + ctrl[1][j], lo, hi).astype(np.float32)
        return pol
#@elif method == "plas"
    # [PC:input] VAE, latent policy, twin critics
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    actor = DetActor(enc, 2 * act_dim, H, scale=cfg["max_latent"]).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr_critic"])
    lam = cfg["lambda_q"]

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device)
        return vae.decode(x, actor(x))[0].cpu().numpy()
#@elif method == "prdc"
    # [PC:input] actor and twin critics
    actor = DetActor(enc, act_dim, H).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr_critic"])
    # [PC:keys] nearest-neighbour keys
    with torch.no_grad():
        keys = torch.cat([cfg["beta"] * enc(T["obs"]), T["act"]], dim=-1)

    def nearest_action(x, a):
        query = torch.cat([cfg["beta"] * enc(x), a], dim=-1)
        best_d = torch.full((query.shape[0],), float("inf"), device=device)
        best_i = torch.zeros(query.shape[0], dtype=torch.long, device=device)
        for c in range(0, N, 16_384):            # 메모리를 아끼려고 나눠서 거리 계산
            d, i = torch.cdist(query, keys[c:c + 16_384]).min(dim=1)
            better = d < best_d
            best_d, best_i = torch.where(better, d, best_d), torch.where(better, i + c, best_i)
        return T["act"][best_i]

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[0].cpu().numpy()
#@elif method == "iql"
    # [PC:input] value network, twin critics, policy
    vnet = QNet(enc, 0, H).to(device)
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
    actor = GaussianActor(enc, act_dim, H).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_v = optim.Adam(vnet.parameters(), lr=cfg["lr_critic"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    no_act = torch.zeros(B, 0, device=device)

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method in ("tt", "diffuser", "dd")
    # [PC:input] sequence model of trajectories from D
    n_obs = enc.out_dim
    S_mu, S_sd = data["obs"].mean(0), data["obs"].std(0) + 1e-3
    norm_s = lambda x: (np.asarray(x, np.float32) - S_mu) / S_sd
    rtg = discounted_rtg(data["rew"], eps, gamma)
#@if method == "tt"
    L, V = cfg["seq_len"], cfg["bins"]
    X_all = np.concatenate([data["obs"], data["act"], data["rew"][:, None], rtg[:, None]], 1).astype(np.float64)
    disc = Discretizer(X_all, V)
    D = X_all.shape[1]
    T["tok"] = to_t(disc.encode(X_all), device, torch.long)
    model = TrajGPT(D, V, L, cfg["d_model"], cfg["n_layer"], cfg["n_head"]).to(device)
    starts = seq_index(eps, L)
    # [PC:params] parameters
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    centers = torch.as_tensor(disc.centers, device=device, dtype=torch.float32)

    @torch.no_grad()
    def policy(s):
        """표본 beam 계획 (Janner 2021의 beam search를 단순화): W개 후보가 행동 토큰을 표본하고, 보상·가치 토큰은
        기댓값, 다음 상태 토큰은 표본으로 이어 간다. 점수 = Σ γ^h r̂_h + γ^(H−1) R̂_H. 가장 좋은 후보의 첫 행동."""
        W, Hp = cfg["beam"], cfg["plan_horizon"]
        full = np.concatenate([np.asarray(s, np.float64), np.zeros(D - n_obs)])[None]
        st = torch.as_tensor(disc.encode(full), device=device)[:, :n_obs].repeat(W, 1)
        seq, score, first = st, torch.zeros(W, device=device), None
        for h in range(Hp):
            for d in range(n_obs, D):
                logits = model(seq)[:, -1]
                if d < n_obs + act_dim:
                    nxt = torch.distributions.Categorical(logits=logits / cfg["temperature"]).sample()
                else:
                    p = logits.softmax(-1)
                    val = (p * centers[:, d]).sum(-1)
                    nxt = (p * torch.arange(V, device=device)).sum(-1).round().long()
                    if d == n_obs + act_dim:
                        score += gamma ** h * val
                    elif h == Hp - 1:
                        score += gamma ** h * val
                seq = torch.cat([seq, nxt[:, None]], 1)
            if first is None:
                first = seq[:, n_obs:n_obs + act_dim].clone()
            if h < Hp - 1:
                for d in range(n_obs):
                    logits = model(seq)[:, -1]
                    seq = torch.cat([seq, torch.distributions.Categorical(logits=logits).sample()[:, None]], 1)
        best = int(score.argmax())
        a = centers[first[best], torch.arange(n_obs, n_obs + act_dim, device=device)]
        return a.cpu().numpy().astype(np.float32).clip(-1, 1)
#@else
    Hz = cfg["plan_horizon"]
    starts = seq_index(eps, Hz)
    S_n = to_t(norm_s(data["obs"]), device)
    A_t = T["act"]
    diff = DDPM(cfg["diffusion_steps"], device)
#@if method == "diffuser"
    C = n_obs + act_dim
    model = TemporalUNet(C, cfg["unet_base"]).to(device)
    value = TrajValue(C, Hz, cfg["unet_base"]).to(device)
    R_t = to_t(rtg, device)
    R_scale = float(np.abs(rtg).max() + 1e-6)
    # [PC:params] parameters
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    opt_v = optim.Adam(value.parameters(), lr=cfg["lr"])

    @torch.no_grad()
    def policy(s):
        """값 기울기 guidance로 후보 K개 표본 (s_0 고정) → 가치가 가장 큰 계획의 첫 행동."""
        K = cfg["candidates"]
        s0 = to_t(norm_s(s), device)
        x = torch.randn(K, Hz, C, device=device)
        for t in reversed(range(diff.T)):
            x[:, 0, :n_obs] = s0
            tt = torch.full((K,), t, device=device, dtype=torch.long)
            x = diff.step(x, t, model(x, tt))
            with torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                g = torch.autograd.grad(value(xg, tt).sum(), xg)[0]
            x = x + cfg["guide_scale"] * g
            x[:, 0, :n_obs] = s0
        best = int(value(x, torch.zeros(K, device=device, dtype=torch.long)).argmax())
        return x[best, 0, n_obs:].clamp(-1, 1).cpu().numpy().astype(np.float32)
#@else
    C = n_obs
    model = TemporalUNet(C, cfg["unet_base"], cond_dim=1).to(device)
    inv = nn.Sequential(nn.Linear(2 * n_obs, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, act_dim)).to(device)
    R_lo, R_hi = float(rtg.min()), float(rtg.max())
    Y_t = to_t((rtg - R_lo) / (R_hi - R_lo + 1e-6), device)
    # [PC:params] parameters
    opt = optim.Adam(list(model.parameters()) + list(inv.parameters()), lr=cfg["lr"])

    @torch.no_grad()
    def policy(s):
        """반환 조건부 classifier-free guidance로 상태열 표본 (s_0 고정) → 역동역학 f(s_0, s_1)로 행동."""
        s0 = to_t(norm_s(s), device)[None]
        x = torch.randn(1, Hz, C, device=device)
        y = torch.full((1, 1), cfg["target_return"], device=device)
        for t in reversed(range(diff.T)):
            x[:, 0] = s0
            tt = torch.full((1,), t, device=device, dtype=torch.long)
            e_c, e_u = model(x, tt, y), model(x, tt, torch.zeros_like(y) - 1)
            x = diff.step(x, t, e_u + cfg["guidance_w"] * (e_c - e_u))
        x[:, 0] = s0
        return torch.tanh(inv(torch.cat([x[0, 0], x[0, 1]], -1))).cpu().numpy().astype(np.float32)
#@endif
#@endif
#@elif method == "dt"
    # [PC:input] causal Transformer, context K
    K, scale = cfg["context"], cfg["return_scale"]
    max_len = int(env.spec.max_episode_steps)
    model = DecisionTransformer(enc, act_dim, cfg["d_model"], cfg["n_layer"], cfg["n_head"], max_len, DISCRETE).to(device)
    # [PC:params] parameters
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    r_target = cfg["target_return"]
    # [PC:rtg] returns-to-go
    rtg = np.zeros(N, dtype=np.float32)
    ts = np.zeros(N, dtype=np.int64)
    for start, length, _, _ in eps:
        r = data["rew"][start:start + length]
        rtg[start:start + length] = np.cumsum(r[::-1])[::-1]
        ts[start:start + length] = np.arange(length)
    T["rtg"], T["ts"] = to_t(rtg / scale, device), to_t(ts, device, torch.long)
    ep_start = np.concatenate([[e[0]] * e[1] for e in eps]).astype(np.int64)

    def segments(n):
        """끝 위치 j를 뽑아 [j-K+1, j] 구간. episode 시작 앞은 왼쪽 padding."""
        j = rng.integers(0, N, size=n)
        idx = j[:, None] + np.arange(-K + 1, 1)[None, :]
        pad = idx < ep_start[j][:, None]
        idx = torch.as_tensor(np.where(pad, j[:, None], idx), device=device)
        pad = torch.as_tensor(pad, device=device)
        return T["rtg"][idx].unsqueeze(-1), T["obs"][idx], T["act"][idx], T["ts"][idx], pad

    def make_dt_policy():
        """상태를 가진 정책: 최근 K step의 (R̂, s, a, t)를 들고 다닌다."""
        hist = dict(r=[], s=[], a=[], t=[])
        state = dict(R=r_target / scale, last_r=None)

        @torch.no_grad()
        def act(s, r_prev=None):
            if r_prev is not None:
                state["R"] -= r_prev / scale
            hist["r"].append(state["R"])
            hist["s"].append(s)
            hist["a"].append(0 if DISCRETE else np.zeros(act_dim, dtype=np.float32))
            hist["t"].append(min(len(hist["t"]), max_len))
            sl = slice(-K, None)
            r_ = to_t(hist["r"][sl], device).view(1, -1, 1)
            s_ = to_t(np.asarray(hist["s"][sl]), device, torch.long if enc.discrete_obs else torch.float32).unsqueeze(0)
            a_ = to_t(np.asarray(hist["a"][sl]), device, torch.long if DISCRETE else torch.float32).unsqueeze(0)
            t_ = to_t(hist["t"][sl], device, torch.long).unsqueeze(0)
            out = model(r_, s_, a_, t_, torch.zeros_like(t_, dtype=torch.bool))[0, -1]
            a = int(out.argmax()) if DISCRETE else out.cpu().numpy().astype(np.float32)
            hist["a"][-1] = a
            return a
        return act
#@endif

    def run_episodes(make_policy, n, start_seed, label=False):
        """정책 실행 (평가만, 데이터에 넣지 않음). make_policy()는 episode마다 새 정책(DT는 상태가 있음)."""
        rets, total = [], 0
        for k in range(n):
            pol = make_policy()
            s, _ = env.reset(seed=start_seed + k)
            ret, length, r = 0.0, 0, None
            while True:
                a = pol(s, r) if method_is_dt else pol(s)
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            rets.append(ret)
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return float(np.mean(rets))
#@if method == "dt"
    method_is_dt = True
    make_policy = make_dt_policy
#@elif method == "maple"
    method_is_dt = True                           # 정책이 (s, 직전 보상)을 받는다
    make_policy = make_ctx_policy
#@elif method == "lqrflm"
    method_is_dt = False
    make_policy = make_lqr_policy                 # 제어기는 시간 t에 따라 다르다
#@else
    method_is_dt = False
    make_policy = lambda: policy
#@endif
#@if method == "plas"

    # [PC:vae_pre] VAE pre-training
    for v in range(cfg["vae_steps"]):
        s, a, _, _, _ = batch()
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
    print(f"[vae] pre-trained {cfg['vae_steps']} steps loss={loss_v.detach().item():.4f}", flush=True)
#@endif
#@if method == "lqrflm"

    # [PC:prior] global Gaussian prior over (x, u, x')
    mu0, S0 = ZX.mean(0), np.cov(ZX.T) + 1e-6 * np.eye(ZX.shape[1])
    # [PC:behavior] behavior controller fitted to D
    A1 = np.hstack([X, np.ones((N, 1))])
    Wb = np.linalg.lstsq(A1, U, rcond=None)[0]
    Sb0 = np.atleast_2d(np.cov((U - A1 @ Wb).T)) + 1e-4 * np.eye(m)
    beh = (np.repeat(Wb[:n].T[None], HZ, 0), np.repeat(Wb[n][None], HZ, 0), np.repeat(Sb0[None], HZ, 0))
    ctrl = [v.copy() for v in beh]
    dyn = tuple(np.repeat(v[None], HZ, 0) for v in cond(mu0, S0))
    eps_kl = cfg["kl_step"] * HZ
    print(f"[behavior] K={np.round(Wb[:n].T.ravel(), 3).tolist()} k={np.round(Wb[n], 3).tolist()} "
          f"return={run_episodes(make_policy, cfg['eval_episodes'], seed + 10_000):.2f}", flush=True)
    total_steps = max(1, total_steps // HZ)               # 반복 수 I = 예산 / T
#@endif
#@if method == "bremen"

    # [PC:model_train] ensemble maximum likelihood on D
    for v in range(cfg["model_steps"]):
        i = torch.as_tensor(rng.integers(0, N, size=(cfg["model_n"], B)), device=device)
        loss_m = model.nll(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])
        opt_m.zero_grad()
        loss_m.backward()
        opt_m.step()
    print(f"[model] {cfg['model_steps']} steps nll={loss_m.item():.3f}", flush=True)
    # [PC:bc_init] behavior-cloning start
    for v in range(cfg["bc_init_steps"]):
        s, a, _, _, _ = batch()
        loss_b = -actor.log_prob(s, a).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()
    print(f"[bc init] {cfg['bc_init_steps']} steps nll={loss_b.item():.3f}", flush=True)
    total_steps = max(1, total_steps // spi)             # 반복 수 I = 예산 / (rollout 수 × h)
#@endif
#@if method in ("mopo", "combo", "mobile", "rambo", "moose", "maple")

    # [PC:model_train] ensemble maximum likelihood on D
    for v in range(cfg["model_steps"]):
        i = torch.as_tensor(rng.integers(0, N, size=(cfg["model_n"], B)), device=device)
        loss_m = model.nll(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])
        opt_m.zero_grad()
        loss_m.backward()
        opt_m.step()
    with torch.no_grad():
        i = torch.as_tensor(rng.integers(0, N, size=2048), device=device)
        mean, _ = model(T["obs"][i], T["act"][i])
        mse = ((mean - model.target(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])) ** 2).mean().item()
    print(f"[model] {cfg['model_steps']} steps nll={loss_m.item():.3f} mse(normalized)={mse:.4f}", flush=True)
#@if method == "moose"
    # [PC:vae_pre] behavior VAE (reconstruction error = distance from the data)
    for v in range(cfg["vae_steps"]):
        s, a, _, _, _ = batch()
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
    with torch.no_grad():
        s, a, _, _, _ = batch(2048)
        err_scale = ((vae(s, a)[0] - a) ** 2).sum(-1).mean().item() + 1e-6
#@endif
    # [PC:dmodel] empty model buffer
#@if method == "maple"
    D_model = TensorBuffer(cfg["rollout_batch"] * cfg["horizon"] * cfg["model_retain"], T["obs_full"].shape[1], act_dim, device)
#@else
    D_model = TensorBuffer(cfg["rollout_batch"] * cfg["horizon"] * cfg["model_retain"], enc.out_dim, act_dim, device)
#@endif
#@endif

    t0 = time.time()
    # [PC:g_loop] gradient steps on the fixed dataset
    for g in range(1, total_steps + 1):
#@if method == "dt"
        # [PC:seq_sample] segments of K steps
        r_, s_, a_, t_, pad = segments(B)
        # [PC:predict] action prediction from state tokens
        out = model(r_, s_, a_, t_, pad)
        # [PC:loss] masked action loss
        keep = (~pad).float()
        if DISCRETE:
            loss = (F.cross_entropy(out.reshape(-1, act_dim), a_.reshape(-1), reduction="none") * keep.reshape(-1)).sum() / keep.sum()
        else:
            loss = (((out - a_) ** 2).sum(-1) * keep).sum() / keep.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
#@elif method in ("tt", "diffuser", "dd")
        # [PC:seq_sample] trajectory segments from D
#@if method == "tt"
        j = torch.as_tensor(starts[rng.integers(0, len(starts), B)], device=device)
        tok = T["tok"][j[:, None] + torch.arange(L, device=device)[None]].reshape(B, -1)
        # [PC:loss] next-token cross-entropy over every dimension
        logits = model(tok[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), tok[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
#@else
        j = torch.as_tensor(starts[rng.integers(0, len(starts), B)], device=device)
        idx = j[:, None] + torch.arange(Hz, device=device)[None]
#@if method == "diffuser"
        x0 = torch.cat([S_n[idx], A_t[idx]], -1)
#@else
        x0 = S_n[idx]
        y = Y_t[j][:, None]
        y = torch.where(torch.rand_like(y) < cfg["cond_dropout"], torch.zeros_like(y) - 1, y)
#@endif
        t = torch.as_tensor(rng.integers(0, diff.T, B), device=device)
        noise = torch.randn_like(x0)
        xt = diff.q_sample(x0, t, noise)
        xt[:, 0, :n_obs] = x0[:, 0, :n_obs]                     # 첫 상태는 조건 (inpainting)
        # [PC:loss] denoising loss
#@if method == "diffuser"
        e_hat = model(xt, t)
        keep = torch.ones_like(x0)
        keep[:, 0, :n_obs] = 0.0                                 # 조건으로 고정한 첫 상태는 손실에서 뺀다
        loss = (((e_hat - noise) ** 2) * keep).sum() / keep.sum()
        loss_v = F.mse_loss(value(xt, t), R_t[j] / R_scale)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
#@else
        loss = F.mse_loss(model(xt, t, y)[:, 1:], noise[:, 1:])
        s_pair = S_n[j[:, None] + torch.arange(2, device=device)[None]]
        loss = loss + F.mse_loss(torch.tanh(inv(s_pair.flatten(1))), A_t[j])
#@endif
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
#@endif
#@elif method not in ("mopo", "combo", "mobile", "rambo", "moose", "maple", "bremen", "lqrflm")
        # [PC:sample] minibatch from D
        s, a, r, s2, d = batch()
#@endif
#@if method == "bcq"
        # [PC:vae_update] VAE update
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        # [PC:targets] targets from n decoded and perturbed actions
        with torch.no_grad():
            s2r = s2.repeat_interleave(n_s, dim=0)
            a2 = actor_t(s2r, vae.decode(s2r))
            t1, t2 = q1_t(s2r, a2), q2_t(s2r, a2)
            qt = (lam * torch.min(t1, t2) + (1 - lam) * torch.max(t1, t2)).view(B, n_s).max(1).values
            y = r + gamma * (1 - d) * qt
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] perturbation update
        loss_a = -q1(s, actor(s, vae.decode(s).detach())).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(q1, q1_t)
        soft(q2, q2_t)
        soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f} loss_vae={loss_v.detach().item():.4f}"
#@elif method == "dbcq"
        # [PC:vae_update] behavior classifier
        logits = imt(s)
        loss_i = F.cross_entropy(logits, a) + 1e-2 * logits.pow(2).mean()
        opt_i.zero_grad()
        loss_i.backward()
        opt_i.step()
        with torch.no_grad():
            # [PC:allowed] allowed actions at s'
            a2 = allowed_argmax(q(s2), imt(s2))
            # [PC:targets] target with the allowed argmax
            y = r + gamma * (1 - d) * q_t(s2).gather(1, a2[:, None]).squeeze(1)
        # [PC:critic_update] Huber loss
        loss_q = F.smooth_l1_loss(q(s).gather(1, a[:, None]).squeeze(1), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:hard_update] hard target update
        if g % cfg["target_update"] == 0:
            q_t.load_state_dict(q.state_dict())
        info = f"loss_q={loss_q.detach().item():.4f} loss_bc={loss_i.detach().item():.4f}"
#@elif method == "crr"
        # [PC:targets] mean target over m sampled actions
        with torch.no_grad():
            s2r = s2.repeat_interleave(m, dim=0)
            y = r + gamma * (1 - d) * q_t(s2r, actor(s2r)[0]).view(B, m).mean(1)
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(qn(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:advantage] advantage of the dataset action
        with torch.no_grad():
            sr = s.repeat_interleave(m, dim=0)
            adv = qn(s, a) - qn(sr, actor(sr)[0]).view(B, m).mean(1)
            w = torch.clamp(torch.exp(adv / cfg["beta"]), max=cfg["w_max"])
        # [PC:actor_update] weighted regression
        loss_a = -(w * actor.log_prob(s, a)).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(qn, q_t)
        info = f"loss_q={loss_q.detach().item():.3f} w_mean={w.mean().detach().item():.3f}"
#@elif method == "td3bc"
        # [PC:targets] target with clipped noise on the target action
        with torch.no_grad():
            noise = (torch.randn_like(a) * cfg["policy_noise"]).clamp(-cfg["noise_clip"], cfg["noise_clip"])
            a2 = (actor_t(s2) + noise).clamp(-1, 1)
            y = r + gamma * (1 - d) * torch.min(q1_t(s2, a2), q2_t(s2, a2))
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        if g % cfg["policy_delay"] == 0:
            # [PC:actor_update] delayed actor update: λ Q / mean|Q| + behavior cloning
            pi = actor(s)
            qv = q1(s, pi)
            lam = cfg["alpha_bc"] / qv.abs().mean().detach()
            loss_a = -lam * qv.mean() + F.mse_loss(pi, a)
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            # [PC:soft_update] soft target update
            soft(q1, q1_t)
            soft(q2, q2_t)
            soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f}"
#@elif method == "awac"
        # [PC:targets] target with a policy action at s'
        with torch.no_grad():
            y = r + gamma * (1 - d) * q_min(qs_t, s2, actor(s2)[0])
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(qs[0](s, a), y) + F.mse_loss(qs[1](s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:advantage] advantage of the dataset action, weights normalized over the batch
        with torch.no_grad():
            sr = s.repeat_interleave(m, dim=0)
            adv = q_min(qs, s, a) - q_min(qs, sr, actor(sr)[0]).view(B, m).mean(1)
            w = (torch.softmax(adv / cfg["lam"], 0) * B).clamp(max=cfg["w_max"])
        # [PC:actor_update] advantage-weighted actor update
        loss_a = -(w * actor.log_prob(s, a)).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} w_max={w.max().detach().item():.2f}"
#@elif method == "bear"
        # [PC:vae_update] behavior VAE
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        # [PC:targets] soft clipped double-Q over n policy actions at s'
        with torch.no_grad():
            s2r = s2.repeat_interleave(n, dim=0)
            qq = q_all(qs_t, s2r, actor(s2r)[0])
            qt = (cfg["lambda_q"] * qq.min(0).values + (1 - cfg["lambda_q"]) * qq.max(0).values).view(B, n).max(1).values
            y = r + gamma * (1 - d) * qt
        # [PC:critic_update] critic ensemble update
        loss_q = ((q_all(qs, s, a) - y) ** 2).mean(1).sum()
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:mmd] MMD between policy samples and behavior (VAE) samples
        sr = s.repeat_interleave(n, dim=0)
        a_pi = actor(sr)[0]
        with torch.no_grad():
            a_b = vae.decode(sr)
        dist = mmd(a_pi.view(B, n, -1), a_b.view(B, n, -1), cfg["mmd_sigma"])
        # [PC:actor_update] actor: maximize min Q subject to MMD <= ε (Lagrange multiplier)
        lag = log_lag.exp().detach()
        loss_a = (-q_all(qs, sr, a_pi).min(0).values.view(B, n).mean(1) + lag * (dist - cfg["epsilon"])).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:lagrange] dual ascent on the multiplier
        loss_l = -(log_lag.exp() * (dist.detach() - cfg["epsilon"])).mean()
        opt_l.zero_grad()
        loss_l.backward()
        opt_l.step()
        with torch.no_grad():
            log_lag.clamp_(-5.0, 10.0)
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} mmd={dist.mean().detach().item():.3f} lag={lag.item():.2f}"
#@elif method in ("cql", "edac", "mcq")
        alpha = log_alpha.exp().detach()
#@if method == "mcq"
        # [PC:vae_update] behavior CVAE
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
#@endif
        # [PC:targets] soft target
        with torch.no_grad():
            a2, logp2, _ = actor(s2)
            y = r + gamma * (1 - d) * (q_all(qs_t, s2, a2).min(0).values - alpha * logp2)
#@if method == "cql"
        q_data = q_all(qs, s, a)
        # [PC:cql_term] conservative term
        n = cfg["n_sample"]
        sr, s2r = s.repeat_interleave(n, dim=0), s2.repeat_interleave(n, dim=0)
        with torch.no_grad():
            a_rand = torch.rand(B * n, act_dim, device=device) * 2 - 1
            a_cur, lp_cur, _ = actor(sr)
            a_nxt, lp_nxt, _ = actor(s2r)
        lp_rand = -act_dim * np.log(2.0)
        cat = torch.cat([(q_all(qs, sr, a_rand) - lp_rand).view(-1, B, n), (q_all(qs, sr, a_cur) - lp_cur).view(-1, B, n),
                         (q_all(qs, sr, a_nxt) - lp_nxt).view(-1, B, n)], dim=2)
        penalty = (torch.logsumexp(cat, dim=2) - q_data).mean(1).sum()
        # [PC:critic_update] critic update with the conservative term
        loss_q = ((q_data - y) ** 2).mean(1).sum() + cfg["alpha_cql"] * penalty
        info_extra = f" cql={penalty.detach().item():.3f}"
#@elif method == "edac"
        # [PC:diversity] gradient diversity of the ensemble
        a_rep = a.unsqueeze(0).repeat(len(qs), 1, 1).requires_grad_(True)
        q_data = torch.stack([qn(s, a_rep[i]) for i, qn in enumerate(qs)])
        grads = torch.autograd.grad(q_data.sum(), a_rep, create_graph=True)[0]           # (N, B, A)
        grads = grads / (grads.norm(dim=-1, keepdim=True) + 1e-10)
        cos = torch.einsum("nba,mba->bnm", grads, grads)
        off = 1 - torch.eye(len(qs), device=device)
        es = (cos * off).sum((1, 2)).mean() / (len(qs) - 1)
        # [PC:critic_update] ensemble update with diversity
        loss_q = ((q_data - y) ** 2).mean(1).sum() + cfg["eta"] * es
        info_extra = f" es={es.detach().item():.3f}"
#@else
        # [PC:pseudo] pseudo targets for policy (OOD) actions
        with torch.no_grad():
            n = cfg["n_sample"]
            x_ood = torch.cat([s, s2])
            a_ood = actor(x_ood)[0]
            xr = x_ood.repeat_interleave(n, dim=0)
            q_o = q_all(qs, xr, vae.decode(xr)).min(0).values.view(-1, n).max(1).values
        # [PC:critic_update] in-distribution and pseudo-target losses
        lam = cfg["lambda_in"]
        loss_q = lam * ((q_all(qs, s, a) - y) ** 2).mean(1).sum() + (1 - lam) * ((q_all(qs, x_ood, a_ood) - q_o) ** 2).mean(1).sum()
        info_extra = f" q_ood={q_o.mean().detach().item():.2f}"
#@endif
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] actor update
        a_new, logp, _ = actor(s)
        loss_a = (alpha * logp - q_all(qs, s, a_new).min(0).values).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:alpha_update] temperature update
        loss_al = -(log_alpha * (logp.detach() + h_target)).mean()
        opt_al.zero_grad()
        loss_al.backward()
        opt_al.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} alpha={alpha.detach().item():.3f}" + info_extra
#@elif method in ("mopo", "combo", "mobile", "rambo", "moose", "maple")
        # [PC:if_rollout] model rollouts from dataset states
        if g % cfg["rollout_freq"] == 1 or cfg["rollout_freq"] == 1:
            with torch.no_grad():
#@if method == "maple"
                xf = T["obs_full"][torch.as_tensor(rng.integers(0, N, size=cfg["rollout_batch"]), device=device)]
                member = torch.randint(0, cfg["model_n"], (len(xf),), device=device)    # rollout마다 멤버 하나로 고정
                for h in range(cfg["horizon"]):
                    x = xf[:, :enc.out_dim]
                    u = actor(xf)[0]
                    x2, rr, _, m_mean, m_std = model.sample(x, u, member)
                    rr = model_reward(x, u, x2, rr)
                    f_new = transition_feature(x, u, rr, x2)            # 문맥에는 벌점 전 보상
                    # [PC:penalty] uncertainty penalty
                    rr = rr - lam * m_std.norm(dim=-1).max(0).values
                    dd = model_done(x2)
                    x2f = torch.cat([x2, xf[:, enc.out_dim + F_dim:], f_new], -1)
                    D_model.add(s=xf, a=u, r=rr, s2=x2f, d=dd)
                    keep = dd == 0
                    xf, member = x2f[keep], member[keep]
                    if len(xf) == 0:
                        break
#@else
                x = T["obs"][torch.as_tensor(rng.integers(0, N, size=cfg["rollout_batch"]), device=device)]
                for h in range(cfg["horizon"]):
                    u = actor(x)[0]
                    x2, rr, _, m_mean, m_std = model.sample(x, u)
                    rr = model_reward(x, u, x2, rr)
#@if method == "mopo"
                    # [PC:penalty] uncertainty penalty
                    rr = rr - lam * m_std.norm(dim=-1).max(0).values
#@elif method == "moose"
                    # [PC:penalty] reconstruction-error penalty
                    rr = rr - lam * ((vae(x, u)[0] - u) ** 2).sum(-1) / err_scale
#@endif
                    dd = model_done(x2)
                    D_model.add(s=x, a=u, r=rr, s2=x2, d=dd)
                    x = x2[dd == 0]
                    if len(x) == 0:
                        break
#@endif
#@if method == "rambo"
        # [PC:adv_update] adversarial model update
        if g % cfg["adv_freq"] == 0:
            for _ in range(cfg["adv_steps"]):
                i = torch.as_tensor(rng.integers(0, N, size=(cfg["model_n"], B)), device=device)
                loss_nll = model.nll(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])
                x = batch()[0]
                with torch.no_grad():
                    u = actor(x)[0]
                    x2, rr, idx, _, _ = model.sample(x, u)
                    rr_used = model_reward(x, u, x2, rr)
                    v2 = q_all(qs, x2, actor(x2)[0]).min(0).values
                    adv = rr_used + gamma * (1 - model_done(x2)) * v2 - q_all(qs, x, u).min(0).values
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                mean, lv = model(x, u)
                ar = torch.arange(len(x), device=device)
                tgt = model.target(x, u, x2, rr)
                logp = -0.5 * (((tgt - mean[idx, ar]) ** 2) * torch.exp(-lv[idx, ar]) + lv[idx, ar]).sum(-1)
                loss_m = loss_nll + cfg["adv_weight"] * (adv * logp).mean()
                opt_m.zero_grad()
                loss_m.backward()
                opt_m.step()
#@endif
        # [PC:sample] real minibatch from D
        s, a, r, s2, d = batch()
#@if method == "maple"
        i = torch.as_tensor(rng.integers(0, N, size=B), device=device)
        s, a, r, s2, d = T["obs_full"][i], T["act"][i], T["rew"][i], T["next_full"][i], T["done"][i]
#@endif
        # [PC:mix] real and model minibatch
        nr = int(B * cfg["real_ratio"])
        mb = D_model.sample(B - nr)
        s, a, r, s2, d = [torch.cat([x[:nr], y]) for x, y in zip((s, a, r, s2, d), mb)]
        is_model = torch.cat([torch.zeros(nr, device=device), torch.ones(B - nr, device=device)])
        alpha = log_alpha.exp().detach()
        # [PC:targets] soft target
        with torch.no_grad():
            a2, logp2, _ = actor(s2)
            y = r + gamma * (1 - d) * (q_all(qs_t, s2, a2).min(0).values - alpha * logp2)
#@if method == "mobile"
            # [PC:penalty] Bellman-target spread over the ensemble
            _, _, _, m_mean, _ = model.sample(s, a)
            s2_i = s.unsqueeze(0) + m_mean[..., :-1]
            a2_i, lp_i, _ = actor(s2_i.reshape(-1, s.shape[1]))
            v_i = (q_all(qs_t, s2_i.reshape(-1, s.shape[1]), a2_i).min(0).values - alpha * lp_i).view(cfg["model_n"], -1)
            s2_flat = s2_i.reshape(-1, s.shape[1])
            r_i = model_reward(s.repeat(cfg["model_n"], 1), a.repeat(cfg["model_n"], 1), s2_flat, m_mean[..., -1].reshape(-1)).view(cfg["model_n"], -1)
            y_i = r_i + gamma * (1 - model_done(s2_i.reshape(-1, s.shape[1])).view(cfg["model_n"], -1)) * v_i
            y = y - lam * is_model * y_i.std(0)
#@endif
        q_data = q_all(qs, s, a)
#@if method == "combo"
        # [PC:combo_term] conservative term on model states
        n = cfg["n_sample"]
        sm = s[nr:].repeat_interleave(n, dim=0)
        with torch.no_grad():
            a_rand = torch.rand(len(sm), act_dim, device=device) * 2 - 1
            a_cur, lp_cur, _ = actor(sm)
        cat = torch.cat([(q_all(qs, sm, a_rand) + act_dim * np.log(2.0)).view(2, -1, n),
                         (q_all(qs, sm, a_cur) - lp_cur).view(2, -1, n)], dim=2)
        pen = (torch.logsumexp(cat, dim=2).mean(1) - q_data[:, :nr].mean(1)).sum()
        # [PC:critic_update] critic update with the conservative term
        loss_q = ((q_data - y) ** 2).mean(1).sum() + lam * pen
#@else
        # [PC:critic_update] critic update
        loss_q = ((q_data - y) ** 2).mean(1).sum()
#@endif
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] actor update
        a_new, logp, _ = actor(s)
        loss_a = (alpha * logp - q_all(qs, s, a_new).min(0).values).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:alpha_update] temperature update
        loss_al = -(log_alpha * (logp.detach() + h_target)).mean()
        opt_al.zero_grad()
        loss_al.backward()
        opt_al.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} alpha={alpha.item():.3f} r_model={mb[2].mean().item():.3f}"
#@elif method == "bremen"
        # [PC:rollout] imagined rollouts with the current policy
        with torch.no_grad():
            x = T["obs"][torch.as_tensor(rng.integers(0, N, size=cfg["rollout_batch"]), device=device)]
            member = torch.randint(0, cfg["model_n"], (len(x),), device=device)
            alive = torch.ones(len(x), device=device)
            S, A, Rw, M = [], [], [], []
            for t in range(cfg["horizon"]):
                u = actor(x)[0]
                x2, rr, _, _, _ = model.sample(x, u, member)
                rr = model_reward(x, u, x2, rr)
                S.append(x)
                A.append(u)
                Rw.append(rr * alive)
                M.append(alive.clone())
                alive = alive * (1 - model_done(x2))
                x = x2
            S, A, Rw, M = torch.stack(S), torch.stack(A), torch.stack(Rw), torch.stack(M)          # (h, B, ...)
            # [PC:gae] advantages
            V = vnet(torch.cat([S.reshape(spi, -1), x]), no_act).view(cfg["horizon"] + 1, -1)
            adv = torch.zeros_like(Rw)
            last = torch.zeros(len(x), device=device)
            for t in reversed(range(cfg["horizon"])):
                nxt_alive = M[t + 1] if t + 1 < cfg["horizon"] else alive
                delta = Rw[t] + gamma * nxt_alive * V[t + 1] - V[t]
                last = delta + gamma * cfg["gae_lambda"] * nxt_alive * last
                adv[t] = last * M[t]
            ret = (adv + V[:-1]).reshape(-1)
            w = M.reshape(-1)
            Sf, Af, advf = S.reshape(spi, -1), A.reshape(spi, -1), adv.reshape(-1)
            advf = (advf - advf[w > 0].mean()) / (advf[w > 0].std() + 1e-8) * w
            lp_old = actor.log_prob(Sf, Af)
            mu_o, ls_o = actor.dist(Sf)
        # [PC:trpo] trust-region step
        surr = lambda: (torch.exp(actor.log_prob(Sf, Af) - lp_old) * advf).sum() / w.sum()
        g_vec = flat_grad(surr())
        fvp = lambda v: flat_grad((flat_grad(kl_to(Sf, mu_o, ls_o), create_graph=True) * v).sum()) + 0.1 * v
        xg, r_cg = torch.zeros_like(g_vec), g_vec.clone()
        p_cg, rr_cg = r_cg.clone(), r_cg @ r_cg
        for _ in range(10):                       # conjugate gradient: F x = g
            Fp = fvp(p_cg)
            al = rr_cg / (p_cg @ Fp + 1e-10)
            xg, r_cg = xg + al * p_cg, r_cg - al * Fp
            rr_new = r_cg @ r_cg
            p_cg, rr_cg = r_cg + rr_new / rr_cg * p_cg, rr_new
        step = torch.sqrt(2 * cfg["max_kl"] / (xg @ fvp(xg) + 1e-10)) * xg
        old = torch.nn.utils.parameters_to_vector(pparams).detach()
        with torch.no_grad():
            base = surr().item()
            for frac in 0.5 ** np.arange(10):     # line search
                torch.nn.utils.vector_to_parameters(old + frac * step, pparams)
                if kl_to(Sf, mu_o, ls_o).item() <= cfg["max_kl"] and surr().item() > base:
                    break
            else:
                torch.nn.utils.vector_to_parameters(old, pparams)
        # [PC:value] value regression
        for _ in range(cfg["vf_epochs"]):
            for idx in torch.randperm(spi, device=device).split(1024):
                loss_v = (((vnet(Sf[idx], no_act[:len(idx)]) - ret[idx]) ** 2) * w[idx]).mean()
                opt_v.zero_grad()
                loss_v.backward()
                opt_v.step()
        info = f"imagined_return={Rw.sum(0).mean().item():.2f} kl={kl_to(Sf, mu_o, ls_o).item():.4f}"
#@elif method == "lqrflm"
        # [PC:forward] trajectory distribution under the current local models
        mz, Cz = forward(ctrl, dyn)
        # [PC:fit] local models refitted on D around it, blended with the prior
        dyn, ne_min = fit_local(mz, Cz)
        mz, Cz = forward(ctrl, dyn)
        # [PC:dual] eta by bisection: KL to the behavior controller = eps T
        lo_e, hi_e = -8.0, 15.0
        for _ in range(30):
            le = 0.5 * (lo_e + hi_e)
            # [PC:lqr] LQR backward pass
            new = backward(10.0 ** le, dyn)
            kl = kl_to_beh(new, mz, Cz)
            if kl > eps_kl:
                lo_e = le
            else:
                hi_e = le
            if abs(kl - eps_kl) < 0.1 * eps_kl:
                break
        ctrl[:] = new
        info = f"log10_eta={le:.2f} kl={kl:.1f} (bound {eps_kl:.1f}) n_eff_min={ne_min:.1f}"
#@elif method == "plas"
        # [PC:targets] targets through the VAE decoder
        with torch.no_grad():
            a2 = vae.decode(s2, actor_t(s2))
            t1, t2 = q1_t(s2, a2), q2_t(s2, a2)
            y = r + gamma * (1 - d) * (lam * torch.min(t1, t2) + (1 - lam) * torch.max(t1, t2))
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:if_delay] delayed policy update
        if g % cfg["policy_delay"] == 0:
            # [PC:actor_update] latent policy update
            loss_a = -q1(s, vae.decode(s, actor(s))).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            # [PC:soft_update] soft target update
            soft(q1, q1_t)
            soft(q2, q2_t)
            soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f}"
#@elif method == "prdc"
        # [PC:targets] TD3 target
        with torch.no_grad():
            noise = (torch.randn_like(a) * cfg["target_noise"]).clamp(-cfg["target_noise_clip"], cfg["target_noise_clip"])
            a2 = (actor_t(s2) + noise).clamp(-1, 1)
            y = r + gamma * (1 - d) * torch.min(q1_t(s2, a2), q2_t(s2, a2))
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:if_delay] delayed policy update
        if g % cfg["policy_delay"] == 0:
            pi = actor(s)
            # [PC:nearest] nearest dataset action
            with torch.no_grad():
                a_nn = nearest_action(s, pi)
            # [PC:actor_update] actor update with the distance term
            qv = q1(s, pi)
            loss_a = -cfg["alpha_q"] / qv.abs().mean().detach() * qv.mean() + ((pi - a_nn) ** 2).sum(-1).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            # [PC:soft_update] soft target update
            soft(q1, q1_t)
            soft(q2, q2_t)
            soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f}"
#@elif method == "iql"
        # [PC:v_update] expectile regression
        with torch.no_grad():
            q_min = torch.min(qs_t[0](s, a), qs_t[1](s, a))
        v = vnet(s, no_act[:len(s)])
        u = q_min - v
        loss_v = (torch.abs(cfg["expectile"] - (u < 0).float()) * u ** 2).mean()
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        # [PC:targets] target from V(s')
        with torch.no_grad():
            y = r + gamma * (1 - d) * vnet(s2, no_act[:len(s2)])
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(qs[0](s, a), y) + F.mse_loss(qs[1](s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] advantage-weighted policy update
        w = torch.clamp(torch.exp(cfg["beta"] * (q_min - v.detach())), max=cfg["w_max"])
        loss_a = -(w * actor.log_prob(s, a)).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} loss_v={loss_v.detach().item():.4f}"
#@endif
        if g % cfg["eval_interval"] == 0 or g == total_steps:
#@if method in ("bcq", "dbcq", "plas")
            # [PC:act_rule] policy used for evaluation
#@endif
            # [PC:if_eval] evaluation episodes (not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC:final] final evaluation (judgment)
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
#@if game == "ip"
        loss_b = ((ACT_HIGH * torch.tanh(out) - a) ** 2).sum(-1).mean()
#@else
        loss_b = F.cross_entropy(out, a) if DISCRETE else ((torch.tanh(out) - a) ** 2).sum(-1).mean()
#@endif
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
#@if game == "ip"
        return (ACT_HIGH * torch.tanh(out)).cpu().numpy()
#@else
        return int(out.argmax()) if DISCRETE else torch.tanh(out).cpu().numpy()
#@endif
    bc_ret = run_episodes(lambda: bc_policy, cfg["eval_runs"], seed + 10_000)
    norm = lambda x: round(100.0 * (x - kind_ret[0]) / (kind_ret[1] - kind_ret[0]), 2) if kind_ret[1] != kind_ret[0] else None
    rec.extra = dict(data_transitions=N, random_return=round(kind_ret[0], 3), rule_return=round(kind_ret[1], 3),
                     noisy_return=round(kind_ret[2], 3), data_return=round(float(np.mean([e[2] for e in eps])), 3),
                     offline_return=round(final, 3), bc_return=round(bc_ret, 3),
                     normalized=norm(final), bc_normalized=norm(bc_ret))
    env.close()
    rec.close()
'''

GTRXL = '''

# ======================================================================
# GTrXL 정책 (의사코드 Input): 최근 M개 관측 창 → 게이트 Transformer → 행동 분포·가치
# ======================================================================
class GRUGate(nn.Module):
    """GTrXL의 게이트: 잔차 x + y 대신 GRU식 결합 (b_g > 0이면 처음에는 거의 항등)."""

    def __init__(self, d, bg=2.0):
        super().__init__()
        self.Wr, self.Ur = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.Wz, self.Uz = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.Wg, self.Ug = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.bg = bg

    def forward(self, x, y):
        r = torch.sigmoid(self.Wr(y) + self.Ur(x))
        z = torch.sigmoid(self.Wz(y) + self.Uz(x) - self.bg)
        h = torch.tanh(self.Wg(y) + self.Ug(r * x))
        return (1 - z) * x + z * h


class GTrXLLayer(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.g1, self.g2 = GRUGate(d), GRUGate(d)

    def forward(self, x, mask):
        h = self.ln1(x)
        y = self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = self.g1(x, F.relu(y))
        return self.g2(x, F.relu(self.mlp(self.ln2(x))))


class GTrXLPolicy(nn.Module):
    def __init__(self, enc, n_actions, d, n_layer, n_head, mem_len):
        super().__init__()
        self.enc, self.n_head = enc, n_head
        self.inp = nn.Linear(enc.out_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, mem_len, d))
        self.layers = nn.ModuleList([GTrXLLayer(d, n_head) for _ in range(n_layer)])
        self.pi, self.v = nn.Linear(d, n_actions), nn.Linear(d, 1)

    def forward(self, win, pad):
        """win (B, M, obs), pad (B, M) True = 빈 칸(왼쪽). 마지막 칸 = 현재 관측. 반환: logits (B, A), V (B,)."""
        B, M = pad.shape
        x = self.inp(self.enc(win.reshape(B * M, -1)).view(B, M, -1)) + self.pos[:, :M]
        causal = torch.triu(torch.ones(M, M, dtype=torch.bool, device=x.device), 1)
        blocked = (causal[None] | pad[:, None, :]) & ~torch.eye(M, dtype=torch.bool, device=x.device)[None]
        mask = blocked.repeat_interleave(self.n_head, dim=0)
        for layer in self.layers:
            x = layer(x, mask)
        h = x[:, -1]
        return self.pi(h), self.v(h).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서 (PPO + 게이트 Transformer 기억)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    seed_everything(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    enc = ObsEncoder(env.observation_space)
    nA = env.action_space.n
    M, L = CFG["mem_len"], CFG["rollout_len"]
    # [PC:input] GTrXL policy and value heads
    net = GTrXLPolicy(enc, nA, CFG["d_model"], CFG["n_layer"], CFG["n_head"], M).to(device)
    # [PC:params] parameters
    opt = optim.Adam(net.parameters(), lr=CFG["lr"])
    gamma, lam, clip = CFG["gamma"], CFG["gae_lambda"], CFG["clip"]
    obs_dim = int(np.prod(env.observation_space.shape))
    # [PC:memory] rollout storage and episode memory
    hist = deque(maxlen=M)

    def window():
        w = np.zeros((M, obs_dim), dtype=np.float32)
        p = np.ones(M, dtype=bool)
        k = len(hist)
        w[M - k:] = np.asarray(hist, dtype=np.float32).reshape(k, obs_dim)
        p[M - k:] = False
        return w, p

    # [PC:counters] counters
    total_step, ep_ret, ep_len = 0, 0.0, 0
    s, _ = env.reset(seed=seed)
    hist.append(s)
    t0 = time.time()
    # [PC:ep_loop] main loop
    while total_step < total_steps:
        Wb, Pb, Ab, LPb, Rb, Vb, Tb, Eb, Bb = [], [], [], [], [], [], [], [], []
        # [PC:t_loop] collect a rollout
        for t in range(L):
            w, p = window()
            # [PC:select] sample from the memory-conditioned policy
            with torch.no_grad():
                logits, v = net(to_t(w[None], device), torch.as_tensor(p[None], device=device))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            # [PC:execute] step and store
            s2, r, terminated, truncated, _ = env.step(int(a))
            ended = terminated or truncated
            boot = 0.0
            if truncated and not terminated:          # 시간 제한: 다음 상태의 가치로 bootstrap
                hist.append(s2)
                with torch.no_grad():
                    w2, p2 = window()
                    boot = float(net(to_t(w2[None], device), torch.as_tensor(p2[None], device=device))[1])
            Wb.append(w)
            Pb.append(p)
            Ab.append(int(a))
            LPb.append(float(dist.log_prob(a)))
            Rb.append(float(r))
            Vb.append(float(v))
            Tb.append(float(terminated))
            Eb.append(float(ended))
            Bb.append(boot)
            ep_ret += float(r)
            ep_len += 1
            total_step += 1
            # [PC:reset] new episode: clear the memory
            if ended:
                rec.episode(total_step, ep_ret, ep_len, is_success(terminated, r))
                s, _ = env.reset()
                hist.clear()
                hist.append(s)
                ep_ret, ep_len = 0.0, 0
            else:
                hist.append(s2)
            if total_step >= total_steps:
                break
        # [PC:targets] GAE targets
        with torch.no_grad():
            w, p = window()
            v_last = float(net(to_t(w[None], device), torch.as_tensor(p[None], device=device))[1])
        n = len(Rb)
        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            if Eb[t]:
                nv, cont = (0.0 if Tb[t] else Bb[t]), 0.0
            else:
                nv, cont = (Vb[t + 1] if t + 1 < n else v_last), 1.0
            delta = Rb[t] + gamma * nv - Vb[t]
            last = delta + gamma * lam * cont * last
            adv[t] = last
        ret = adv + np.asarray(Vb, dtype=np.float32)
        W, P = to_t(np.asarray(Wb), device), torch.as_tensor(np.asarray(Pb), device=device)
        A, LP = torch.as_tensor(Ab, device=device), to_t(LPb, device)
        ADV, RET = to_t((adv - adv.mean()) / (adv.std() + 1e-8), device), to_t(ret, device)
        # [PC:for_j] epochs over random minibatches
        for _ in range(CFG["epochs"]):
            for idx in torch.randperm(n, device=device).split(CFG["minibatch"]):
                logits, v = net(W[idx], P[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                # [PC:actor_update] clipped surrogate
                loss_pi = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean() - CFG["ent_coef"] * dist.entropy().mean()
                # [PC:critic_update] value loss
                loss_v = F.mse_loss(v, RET[idx])
                opt.zero_grad()
                (loss_pi + 0.5 * loss_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        recent = np.mean(rec.returns[-20:]) if rec.returns else float("nan")
        print(f"[step {total_step}] episodes={len(rec.returns)} return(last 20)={recent:.2f} "
              f"loss_pi={loss_pi.detach().item():.3f} loss_v={loss_v.detach().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()
'''
