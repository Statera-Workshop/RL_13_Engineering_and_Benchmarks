# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-06 (세계 모델 · Dreamer · JEPA) 블록. legacy 원본(RL_WG/_legacy/WG-RL-06_Dreamer_JEPA)을 단일 파일 형식으로 옮긴 것.
# 바꾼 점(공통): 종료 목표에는 terminated만 쓴다(legacy는 truncated도 종료로 씀), 예산은 환경 step 수(--steps),
#               결과는 Recorder(train.csv, summary.json) 또는 finish()로 남긴다.

# ====================================================================== Breakout 공통 (env, FIRE, 영상 신경망)
BO_UTILS = '''

#@if game == "bo"
def reset_env(env, seed=None):
    """Breakout은 reset 뒤 FIRE를 눌러야 공이 나온다 (legacy maybe_fire와 같음)."""
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    obs, _, terminated, truncated, _ = env.step(1)
    if terminated or truncated:
        obs, _ = env.reset()
    return obs


def chw(x, device):
    """HWC uint8 [0, 255] (… × 84 × 84 × 3) → CHW float [0, 1]."""
    t = torch.as_tensor(np.asarray(x), device=device).float() / 255.0
    return t.movedim(-1, -3)


class ConvEncoder(nn.Module):
    """legacy SmallEncoder: 84 × 84 × 3 → 벡터."""

    def __init__(self, out_dim):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),
                                  nn.Conv2d(64, 64, 4, 2, 1), nn.ELU(), nn.Flatten())
        self.fc = nn.Linear(64 * 10 * 10, out_dim)

    def forward(self, x):
        lead = x.shape[:-3]
        return self.fc(self.conv(x.reshape(-1, *x.shape[-3:]))).reshape(*lead, -1)


class ConvDecoder(nn.Module):
    """legacy SmallDecoder: 벡터 → 84 × 84 × 3 (sigmoid)."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 64 * 10 * 10), nn.ELU())
        self.deconv = nn.Sequential(nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),
                                    nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ELU())
        self.out = nn.Conv2d(16, 3, 3, 1, 1)

    def forward(self, z):
        lead = z.shape[:-1]
        x = self.deconv(self.fc(z.reshape(-1, z.shape[-1])).view(-1, 64, 10, 10))
        x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out(x)).reshape(*lead, 3, 84, 84)
#@else
def reset_env(env, seed=None):
    return (env.reset(seed=seed) if seed is not None else env.reset())[0]
#@endif
'''

# ====================================================================== W05~W07 세계 모델 + 계획
WMPLAN = BO_UTILS + '''

# ======================================================================
# 세계 모델 (의사코드 Input)
# ======================================================================
#@if model == "latent"
class LatentWorldModel(nn.Module):
    """legacy d_02: s → z (encoder), (z, a) → z' (결정적 동역학), z' → ŝ', r̂, 종료 logit."""

    def __init__(self, obs_dim, act_in, latent, hidden):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.dynamics = nn.Sequential(nn.Linear(latent + act_in, hidden), nn.ELU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, obs_dim))
        self.reward = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.done = nn.Sequential(nn.Linear(latent, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def next_latent(self, z, a):
        return self.dynamics(torch.cat([z, a], dim=-1))
#@else
class GaussianRSSM(nn.Module):
    """legacy d_03/d_04: h_t = GRU(h, [z, a]), prior p(z | h), posterior q(z | h, e(s)), Gaussian z."""

    def __init__(self, obs_dim, act_in, cfg):
        super().__init__()
        H, G, Z, E = cfg["hidden"], cfg["gru_dim"], cfg["stoch_dim"], cfg["embed_dim"]
        self.G, self.Z, self.min_std = G, Z, cfg["min_std"]
        self.enc = nn.Sequential(nn.Linear(obs_dim, H), nn.ELU(), nn.Linear(H, E))
        self.pre = nn.Sequential(nn.Linear(Z + act_in, H), nn.ELU())
        self.gru = nn.GRUCell(H, G)
        self.prior = nn.Sequential(nn.Linear(G, H), nn.ELU(), nn.Linear(H, 2 * Z))
        self.post = nn.Sequential(nn.Linear(G + E, H), nn.ELU(), nn.Linear(H, 2 * Z))
        L = G + Z
        self.obs_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, obs_dim))
        self.rew_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, 1))
        self.done_head = nn.Sequential(nn.Linear(L, H), nn.ELU(), nn.Linear(H, 1))

    def init(self, B, device):
        return torch.zeros(B, self.G, device=device), torch.zeros(B, self.Z, device=device)

    def _sample(self, stats):
        m, r = stats.chunk(2, -1)
        sd = F.softplus(r) + self.min_std
        return m + sd * torch.randn_like(m), m, sd

    def observe(self, h, z, a, e):
        h = self.gru(self.pre(torch.cat([z, a], -1)), h)
        _, pm, ps = self._sample(self.prior(h))
        z, qm, qs = self._sample(self.post(torch.cat([h, e], -1)))
        return h, z, (pm, ps), (qm, qs)

    def imagine(self, h, z, a):
        h = self.gru(self.pre(torch.cat([z, a], -1)), h)
        z, _, _ = self._sample(self.prior(h))
        return h, z

    @staticmethod
    def kl(p, q):
        pm, ps = p
        qm, qs = q
        return (torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)


class EpisodeBuffer:
    """episode 단위 저장, 길이 L 구간 표본 (짧으면 mask로 채움)."""

    def __init__(self, max_episodes):
        self.episodes, self.cur = deque(maxlen=max_episodes), []

    def add(self, s, a, r, term, end):
        self.cur.append((s, a, r, float(term)))
        if end:
            self.episodes.append(self.cur)
            self.cur = []

    def sample(self, B, L, rng):
        cols = [[], [], [], [], []]
        for _ in range(B):
            ep = self.episodes[rng.integers(len(self.episodes))]
            st = rng.integers(0, max(1, len(ep) - 1))
            w = ep[st:st + L]
            pad = L - len(w)
            cols[0].append([x[0] for x in w] + [np.zeros_like(w[0][0])] * pad)
            cols[1].append([x[1] for x in w] + [np.zeros_like(w[0][1])] * pad)
            cols[2].append([x[2] for x in w] + [0.0] * pad)
            cols[3].append([x[3] for x in w] + [0.0] * pad)
            cols[4].append([1.0] * len(w) + [0.0] * pad)
        return [np.asarray(c, dtype=np.float32) for c in cols]
#@endif


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=300, pretrain=20, candidates=32, horizon=5, train_per_episode=2, cem_iters=2, elite=8)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    obs_dim = env.observation_space.shape[0]
#@if game == "cp"
    n_act = env.action_space.n
    act_in = n_act                                 # 이산 행동은 one-hot
    enc_a = lambda a: F.one_hot(torch.as_tensor(np.asarray(a), device=device).long(), n_act).float()
#@else
    act_dim = env.action_space.shape[0]
    act_in = act_dim
    low, high = env.action_space.low, env.action_space.high
    enc_a = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
#@endif
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC:input] model
#@if model == "latent"
    model = LatentWorldModel(obs_dim, act_in, cfg["latent_dim"], cfg["hidden"]).to(device)
#@else
    model = GaussianRSSM(obs_dim, act_in, cfg).to(device)
#@endif
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC:params] parameters
    H, N, gamma = cfg["horizon"], cfg["candidates"], cfg["gamma"]
#@if model == "latent"
    D = deque(maxlen=cfg["buffer_size"])          # (s, a, r, s', terminated)
#@else
    D = EpisodeBuffer(cfg["buffer_episodes"])
#@endif
    # [PC:prefill] random prefill, observation normalization
    S0, s = [], reset_env(env, seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
#@if model == "latent"
        D.append((s, a, float(r), s2, float(terminated)))
#@else
        D.add(s, np.asarray(enc_a(a).cpu()), float(r), terminated, terminated or truncated)
#@endif
        S0.append(s)
        s = reset_env(env) if (terminated or truncated) else s2
#@if model == "rssm"
    if D.cur:                                      # 끝나지 않은 prefill episode도 저장 (다음 episode는 reset부터)
        D.episodes.append(D.cur)
        D.cur = []
#@endif
    mu, sd = np.mean(S0, 0).astype(np.float32), (np.std(S0, 0) + 1e-6).astype(np.float32)
    mu_t, sd_t = T(mu), T(sd)
    norm = lambda x: (x - mu_t) / sd_t
    step = cfg["prefill"]                         # 예산은 prefill 포함

    def train_batch():
#@if model == "latent"
        idx = rng.integers(0, len(D), cfg["batch_size"])
        s_, a_, r_, s2_, d_ = zip(*[D[i] for i in idx])
        sb, s2b, ab, rb, db = norm(T(s_)), norm(T(s2_)), enc_a(a_), T(r_), T(d_)
        z = model.encoder(sb)
        with torch.no_grad():
            z_target = model.encoder(s2b)
        zp = model.next_latent(z, ab)
        loss = F.mse_loss(zp, z_target) + F.mse_loss(model.decoder(zp), s2b) + \\
            F.mse_loss(model.reward(zp).squeeze(-1), rb) + F.binary_cross_entropy_with_logits(model.done(zp).squeeze(-1), db)
#@else
        o, a, r, d, m = (T(x) for x in D.sample(cfg["batch_size"], cfg["seq_len"], rng))
        o = norm(o)
        B, L = o.shape[:2]
        e = model.enc(o)
        h, z = model.init(B, device)
        lat, kl = [], []
        prev_a = torch.zeros_like(a[:, 0])
        for t in range(L):
            h, z, p, q = model.observe(h, z, prev_a, e[:, t])
            lat.append(torch.cat([h, z], -1))
            kl.append(torch.clamp(model.kl(p, q), min=cfg["free_nats"]))
            prev_a = a[:, t]
        lat, valid = torch.stack(lat, 1), m > 0.5
        lv = lat[valid]
        loss = F.mse_loss(model.obs_head(lv), o[valid]) + F.mse_loss(model.rew_head(lv).squeeze(-1), r[valid]) + \\
            F.binary_cross_entropy_with_logits(model.done_head(lv).squeeze(-1), d[valid]) + torch.stack(kl, 1)[valid].mean()
#@endif
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        return loss.item()

    # [PC:pretrain] pretrain
    for _ in range(cfg["pretrain"]):
        loss = train_batch()
    # [PC:ep_loop] planning episodes
    while step < total_steps:
        # [PC:reset] reset
        s = reset_env(env)
        ep_ret, ep_len = 0.0, 0
#@if model == "rssm"
        with torch.no_grad():
            h, z = model.init(1, device)
        a_prev = torch.zeros(1, act_in, device=device)
#@endif
        # [PC:t_loop] steps
        while True:
            with torch.no_grad():
#@if model == "latent"
                # [PC:plan] candidate sequences
                z0 = model.encoder(norm(T(s)).unsqueeze(0)).repeat(N, 1)
#@if game == "cp"
                seqs = rng.integers(0, n_act, size=(N, H))
#@else
                seqs = rng.uniform(low, high, size=(N, H, act_dim)).astype(np.float32)
#@endif
                # [PC:imagine] roll through the latent model
                zz, score, alive = z0, torch.zeros(N, device=device), torch.ones(N, device=device)
                for k in range(H):
                    zz = model.next_latent(zz, enc_a(seqs[:, k]))
                    score += (gamma ** k) * alive * model.reward(zz).squeeze(-1)
                    alive = alive * (1.0 - torch.sigmoid(model.done(zz).squeeze(-1)))
                a = seqs[int(score.argmax())][0]
#@else
                # [PC:filter] posterior filter
                h, z, _, _ = model.observe(h, z, a_prev, model.enc(norm(T(s)).unsqueeze(0)))

                def rollout(acts):
                    """acts: (n, H, act_in) → 점수 (n,)."""
                    n = acts.shape[0]
                    hh, zz = h.repeat(n, 1), z.repeat(n, 1)
                    sc, al = torch.zeros(n, device=device), torch.ones(n, device=device)
                    for k in range(H):
                        hh, zz = model.imagine(hh, zz, acts[:, k])
                        lt = torch.cat([hh, zz], -1)
                        sc += (gamma ** k) * al * model.rew_head(lt).squeeze(-1)
                        al = al * (1.0 - torch.sigmoid(model.done_head(lt).squeeze(-1)))
                    return sc
#@if planner == "shoot"
                # [PC:plan] candidate sequences
#@if game == "cp"
                seqs = rng.integers(0, n_act, size=(N, H))
                acts = F.one_hot(torch.as_tensor(seqs, device=device), n_act).float()
#@else
                seqs = rng.uniform(low, high, size=(N, H, act_dim)).astype(np.float32)
                acts = T(seqs)
#@endif
                # [PC:imagine] roll through the prior
                a = seqs[int(rollout(acts).argmax())][0]
#@else
                # [PC:plan] CEM
#@if game == "cp"
                probs = torch.full((H, n_act), 1.0 / n_act, device=device)
                for _ in range(cfg["cem_iters"]):
                    idx = torch.multinomial(probs.repeat(N, 1), 1).view(N, H)
                    sc = rollout(F.one_hot(idx, n_act).float())
                    elite = idx[sc.topk(cfg["elite"]).indices]
                    probs = F.one_hot(elite, n_act).float().mean(0).clamp(0.05, 0.95)
                    probs = probs / probs.sum(-1, keepdim=True)
                # [PC:imagine] first action of the final distribution
                a = int(probs[0].argmax())
#@else
                lo_t, hi_t = T(low), T(high)
                mean, std = torch.zeros(H, act_dim, device=device), torch.ones(H, act_dim, device=device) * (hi_t - lo_t) / 2
                for _ in range(cfg["cem_iters"]):
                    acts = torch.max(torch.min(mean + std * torch.randn(N, H, act_dim, device=device), hi_t), lo_t)
                    sc = rollout(acts)
                    elite = acts[sc.topk(cfg["elite"]).indices]
                    mean, std = elite.mean(0), elite.std(0) + 1e-3
                # [PC:imagine] first action of the final distribution
                a = mean[0].cpu().numpy()
#@endif
#@endif
#@endif
            a = int(a) if np.ndim(a) == 0 else np.asarray(a, dtype=np.float32)
            # [PC:act] execute, store
            s2, r, terminated, truncated, _ = env.step(a)
#@if model == "latent"
            D.append((s, a, float(r), s2, float(terminated)))
#@else
            a_prev = enc_a([a]) if np.ndim(a) == 0 else enc_a(a).unsqueeze(0)
            D.add(s, a_prev[0].cpu().numpy(), float(r), terminated, terminated or truncated)
#@endif
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        # [PC:train] train on D
        for _ in range(cfg["train_per_episode"]):
            loss = train_batch()
        print(f"[iter] step={step} return={ep_ret:.1f} len={ep_len} model_loss={loss:.4f}", flush=True)
    env.close()
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== W08~W10 Dreamer V1 / V2 / V3
DREAMER = BO_UTILS + '''
#@if version == 3


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)
#@endif


# ======================================================================
# 세계 모델 (의사코드 Input): encoder, RSSM, decoder, 보상·계속 머리
# ======================================================================
#@if version == 3
ACT = nn.SiLU
#@else
ACT = nn.ELU
#@endif


def mlp(i, o, hidden, layers=1):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), ACT()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, o))


class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_in, cfg):
        super().__init__()
        H, G, E = cfg["hidden"], cfg["gru_dim"], cfg["embed_dim"]
        self.G, self.cfg = G, cfg
#@if version == 1
        self.Z = cfg["stoch_dim"]                      # Gaussian z (V1)
        self.Zf = self.Z
#@else
        self.Z, self.K = cfg["stoch_dim"], cfg["stoch_classes"]   # categorical z: Z 변수 × K class
        self.Zf = self.Z * self.K
#@endif
#@if game == "bo"
        self.encoder = ConvEncoder(E)
#@else
        self.encoder = nn.Sequential(nn.Linear(obs_dim, H), nn.LayerNorm(H), ACT(), nn.Linear(H, E))
#@endif
#@if version == 3
        self.pre_gru = nn.Sequential(nn.Linear(self.Zf + act_in, H), nn.LayerNorm(H), ACT())
        self.gru_norm = nn.LayerNorm(G)
#@else
        self.pre_gru = nn.Sequential(nn.Linear(self.Zf + act_in, H), ACT())
#@endif
        self.gru = nn.GRUCell(H, G)
#@if version == 1
        self.prior_net = mlp(G, 2 * self.Z, H)
        self.post_net = mlp(G + E, 2 * self.Z, H)
#@else
        self.prior_net = mlp(G, self.Zf, H)
        self.post_net = mlp(G + E, self.Zf, H)
#@endif
        L = G + self.Zf
        self.latent_dim = L
#@if game == "bo"
        self.decoder = ConvDecoder(L)
#@else
        self.decoder = mlp(L, obs_dim, H)
#@endif
        self.reward = mlp(L, 1, H)
        self.cont = mlp(L, 1, H)

    def init(self, B, device):
#@if version == 1
        return torch.zeros(B, self.G, device=device), torch.zeros(B, self.Z, device=device)
#@else
        return torch.zeros(B, self.G, device=device), torch.zeros(B, self.Z, self.K, device=device)
#@endif

    def latent(self, h, z):
        return torch.cat([h, z.reshape(*z.shape[:len(h.shape) - 1], -1)], -1)

    def embed(self, obs):
#@if version == 3 and game != "bo"
        return self.encoder(symlog(obs))
#@else
        return self.encoder(obs)
#@endif

    def _dist(self, stats):
#@if version == 1
        mean, raw = stats.chunk(2, -1)
        std = F.softplus(raw) + self.cfg["min_std"]
        return mean + std * torch.randn_like(mean), (mean, std)   # 재매개변수화 표본
#@else
        probs = F.softmax(stats.reshape(*stats.shape[:-1], self.Z, self.K), -1)
#@if version == 3
        probs = (1 - self.cfg["unimix"]) * probs + self.cfg["unimix"] / self.K   # unimix
#@endif
        idx = torch.multinomial(probs.reshape(-1, self.K), 1).view(*probs.shape[:-1])
        z = F.one_hot(idx, self.K).float() + probs - probs.detach()              # straight-through
        return z, probs
#@endif

    def _gru(self, h, z, a):
        h = self.gru(self.pre_gru(torch.cat([z.reshape(z.shape[0], -1), a], -1)), h)
#@if version == 3
        h = self.gru_norm(h)
#@endif
        return h

    def observe(self, h, z, a, e):
        h = self._gru(h, z, a)
        _, prior = self._dist(self.prior_net(h))
        z, post = self._dist(self.post_net(torch.cat([h, e], -1)))
        return h, z, prior, post

    def imagine(self, h, z, a):
        h = self._gru(h, z, a)
        z, _ = self._dist(self.prior_net(h))
        return h, z

    def kl_loss(self, prior, post):
#@if version == 1
        (pm, ps), (qm, qs) = prior, post
        kl = (torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)
        return torch.clamp(kl, min=self.cfg["free_nats"])                       # free nats
#@elif version == 2
        kl = lambda p, q: (p * (torch.log(p + 1e-8) - torch.log(q + 1e-8))).sum(-1)
        fb = self.cfg["free_nats"] / self.Z
        lhs = torch.clamp(kl(post.detach(), prior), min=fb).sum(-1)              # prior가 posterior를 따라감
        rhs = torch.clamp(kl(post, prior.detach()), min=fb).sum(-1)              # posterior가 prior 쪽으로
        return self.cfg["kl_balance"] * lhs + (1 - self.cfg["kl_balance"]) * rhs  # KL balancing
#@else
        kl = (post * (torch.log(post + 1e-8) - torch.log(prior + 1e-8))).sum(-1)
        return torch.clamp(kl, min=self.cfg["free_bits"] / self.Z).sum(-1)       # free bits
#@endif


# ======================================================================
# actor · critic
# ======================================================================
class Actor(nn.Module):
#@if game == "hc"
    def __init__(self, L, act_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L, hidden), ACT(), nn.Linear(hidden, hidden), ACT())
        self.mu = nn.Linear(hidden, act_dim)
#@if version == 2
        self.std_head = nn.Linear(hidden, act_dim)
#@else
        self.log_std = nn.Parameter(torch.zeros(act_dim))
#@endif

    def dist(self, lat):
        x = self.net(lat)
#@if version == 2
        std = torch.clamp(F.softplus(self.std_head(x)) + 0.1, max=2.0)
#@else
        std = self.log_std.exp().expand(*x.shape[:-1], -1)
#@endif
        return torch.distributions.Normal(self.mu(x), std)

    def act(self, lat, explore):
        d = self.dist(lat)
#@if version == 2
        return torch.tanh(d.sample() if explore else d.mean)
#@else
        return torch.tanh(d.mean)                                                # legacy: 평균 행동
#@endif

    def imagine(self, lat):
        """반환: (행동, log π, entropy)."""
        d = self.dist(lat)
#@if version == 1
        return torch.tanh(d.rsample()), None, d.entropy().sum(-1)               # pathwise
#@elif version == 2
        raw = d.rsample()
        a = torch.tanh(raw)
        logp = (d.log_prob(raw) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
        return a, logp, d.entropy().sum(-1)
#@else
        raw = d.sample().detach()                                               # 기울기 없음 (REINFORCE만)
        return torch.tanh(raw), d.log_prob(raw).sum(-1), d.entropy().sum(-1)
#@endif
#@else
    def __init__(self, L, n_act, hidden):
        super().__init__()
        self.n = n_act
        self.net = nn.Sequential(nn.Linear(L, hidden), ACT(), nn.Linear(hidden, hidden), ACT(), nn.Linear(hidden, n_act))

    def act(self, lat, explore):
        logits = self.net(lat)
        return torch.distributions.Categorical(logits=logits).sample() if explore else logits.argmax(-1)

    def imagine(self, lat):
        """반환: (one-hot 행동, log π, entropy)."""
        logits = self.net(lat)
        d = torch.distributions.Categorical(logits=logits)
#@if version == 1
        return F.gumbel_softmax(logits, tau=1.0, hard=False), None, d.entropy()  # pathwise (Gumbel-softmax)
#@else
        idx = d.sample()
        one = F.one_hot(idx, self.n).float()
#@if version == 2
        one = one + d.probs - d.probs.detach()                                   # straight-through
#@else
        one = one.detach()                                                       # 기울기 없음
#@endif
        return one, d.log_prob(idx), d.entropy()
#@endif
#@endif


class SequenceBuffer:
    def __init__(self, max_episodes):
        self.episodes, self.cur = deque(maxlen=max_episodes), []

    def add(self, s, a, r, term, end):
        self.cur.append((s, a, r, float(term)))
        if end:
            self.episodes.append(self.cur)
            self.cur = []

    def sample(self, B, L, rng):
        o, a, r, d, m = [], [], [], [], []
        for _ in range(B):
            ep = self.episodes[rng.integers(len(self.episodes))]
            st = rng.integers(0, max(1, len(ep) - 1))
            w = ep[st:st + L]
            pad = L - len(w)
            o.append(np.stack([x[0] for x in w] + [np.zeros_like(w[0][0])] * pad))
            a.append(np.stack([x[1] for x in w] + [np.zeros_like(w[0][1])] * pad))
            r.append([x[2] for x in w] + [0.0] * pad)
            d.append([x[3] for x in w] + [1.0] * pad)
            m.append([1.0] * len(w) + [0.0] * pad)
        return np.stack(o), np.stack(a), np.asarray(r, np.float32), np.asarray(d, np.float32), np.asarray(m, np.float32)
#@if version == 3


class ReturnNormalizer:
    """V3: 5~95 백분위 범위의 EMA, 나누기는 max(1, S)."""

    def __init__(self, decay):
        self.decay, self.scale = decay, 1.0

    def __call__(self, x):
        with torch.no_grad():
            s = max(float(torch.quantile(x, 0.95) - torch.quantile(x, 0.05)), 1.0)
            self.scale = self.decay * self.scale + (1 - self.decay) * s
        return x / max(self.scale, 1.0)
#@endif


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=200, warmup=5, batch_size=4, seq_len=8, horizon=5)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
#@if game == "hc"
    obs_dim, act_in = env.observation_space.shape[0], env.action_space.shape[0]
    enc_a = lambda a: np.asarray(a, dtype=np.float32)
#@else
    obs_dim, act_in = env.observation_space.shape[0], int(env.action_space.n)
    enc_a = lambda a: np.eye(act_in, dtype=np.float32)[int(a)]
#@endif
#@if game == "bo"
    O = lambda x: chw(x, device)                   # uint8 영상 → [0, 1] CHW
#@else
    O = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
#@endif
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC:input] world model, actor, critic
    wm = WorldModel(obs_dim, act_in, cfg).to(device)
    actor = Actor(wm.latent_dim, act_in, cfg["hidden"]).to(device)
    critic = mlp(wm.latent_dim, 1, cfg["hidden"], 2).to(device)
    critic_targ = mlp(wm.latent_dim, 1, cfg["hidden"], 2).to(device)
    critic_targ.load_state_dict(critic.state_dict())
    opt_wm = optim.Adam(wm.parameters(), lr=cfg["lr_world"], eps=1e-5)
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"], eps=1e-5)
    opt_critic = optim.Adam(critic.parameters(), lr=cfg["lr_critic"], eps=1e-5)
    # [PC:params] parameters
    Hz, gamma, lam = cfg["horizon"], cfg["gamma"], cfg["lambda_"]
#@if version == 3
    normalizer = ReturnNormalizer(cfg["return_decay"])
#@endif
    D = SequenceBuffer(cfg["buffer_episodes"])

    def train_world():
        o, a, r, d, m = D.sample(cfg["batch_size"], cfg["seq_len"], rng)
        o, a, r, d, m = O(o), T(a), T(r), T(d), T(m)
        B, L = m.shape
        e = wm.embed(o)
        h, z = wm.init(B, device)
        hs, zs, kls = [], [], []
        prev = torch.zeros_like(a[:, 0])
        for t in range(L):
            h, z, prior, post = wm.observe(h, z, prev, e[:, t])
            hs.append(h)
            zs.append(z)
            kls.append(wm.kl_loss(prior, post))
            prev = a[:, t]
        hs, zs = torch.stack(hs, 1), torch.stack(zs, 1)
        lat = wm.latent(hs, zs)
        v = m > 0.5
        lv = lat[v]
        # 의사코드 wm: world-model loss
#@if version == 3 and game != "bo"
        rec_loss = F.mse_loss(wm.decoder(lv), symlog(o[v]))
        rew_loss = F.mse_loss(wm.reward(lv).squeeze(-1), symlog(r[v]))
#@else
        rec_loss = F.mse_loss(wm.decoder(lv), o[v])
#@if version == 3
        rew_loss = F.mse_loss(wm.reward(lv).squeeze(-1), symlog(r[v]))
#@else
        rew_loss = F.mse_loss(wm.reward(lv).squeeze(-1), r[v])
#@endif
#@endif
        cont_loss = F.binary_cross_entropy_with_logits(wm.cont(lv).squeeze(-1), 1.0 - d[v])
        kl_loss = torch.stack(kls, 1)[v].mean()
        loss = rec_loss + rew_loss + cont_loss + cfg["kl_coef"] * kl_loss
        opt_wm.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt_wm.step()
        return hs.detach()[v], zs.detach()[v], loss.item(), kl_loss.item()

    def train_behavior(h, z):
        # 의사코드 imagine: imagination from every posterior state
        lats, ents, logps = [], [], []
        for _ in range(Hz):
            lat = wm.latent(h, z)
            act, logp, ent = actor.imagine(lat)
            lats.append(lat)
            ents.append(ent)
            logps.append(logp)
            h, z = wm.imagine(h, z, act)
        lats.append(wm.latent(h, z))
        S = torch.stack(lats, 1)                       # (n, H+1, L)
        flat = S[:, :-1].reshape(-1, S.shape[-1])
#@if version == 3
        rew = symexp(wm.reward(flat)).reshape(-1, Hz)
        with torch.no_grad():
            val = symexp(critic_targ(S.reshape(-1, S.shape[-1]))).reshape(-1, Hz + 1)
#@else
        rew = wm.reward(flat).reshape(-1, Hz)
        with torch.no_grad():
            val = critic_targ(S.reshape(-1, S.shape[-1])).reshape(-1, Hz + 1)
#@endif
        cont = torch.sigmoid(wm.cont(flat)).reshape(-1, Hz)
        # 의사코드 lambda: lambda-returns
        G, last = torch.zeros_like(rew), val[:, -1]
        for t in reversed(range(Hz)):
            last = rew[:, t] + gamma * cont[:, t] * ((1 - lam) * val[:, t + 1] + lam * last)
            G[:, t] = last
        # 의사코드 critic: critic regression
        c_in = S[:, :-1].detach().reshape(-1, S.shape[-1])
#@if version == 3
        c_loss = F.mse_loss(critic(c_in).squeeze(-1), symlog(G.detach().reshape(-1)))
#@else
        c_loss = F.mse_loss(critic(c_in).squeeze(-1), G.detach().reshape(-1))
#@endif
        opt_critic.zero_grad()
        c_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_critic.step()
        ent = torch.stack(ents, 1)
        # 의사코드 actor: actor update
#@if version == 1
        a_loss = -G.mean() - cfg["entropy_coef"] * ent.mean()
#@elif version == 2
        with torch.no_grad():
            base = critic(c_in).squeeze(-1).reshape(-1, Hz)
        reinforce = (torch.stack(logps, 1) * (G - base).detach()).mean()
        a_loss = -(cfg["rho"] * reinforce + (1 - cfg["rho"]) * G.mean()) - cfg["entropy_coef"] * ent.mean()
#@else
        with torch.no_grad():
            base = symexp(critic_targ(c_in).squeeze(-1)).reshape(-1, Hz)
        adv = normalizer(G - base).detach()
        a_loss = -(torch.stack(logps, 1) * adv).mean() - cfg["entropy_coef"] * ent.mean()
#@endif
        opt_actor.zero_grad()
        a_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_actor.step()
        # 의사코드 target: soft target update
        with torch.no_grad():
            for tp, p in zip(critic_targ.parameters(), critic.parameters()):
                tp.mul_(1 - cfg["critic_tau"]).add_(cfg["critic_tau"] * p)
        return a_loss.item(), c_loss.item()

    # [PC:prefill] random prefill
    s = reset_env(env, seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        D.add(np.asarray(s), enc_a(a), float(r), terminated, terminated or truncated)
        s = reset_env(env) if (terminated or truncated) else s2
    if D.cur:                                      # 끝나지 않은 prefill episode도 저장
        D.episodes.append(D.cur)
        D.cur = []
    # [PC:warmup] world model only
    for _ in range(cfg["warmup"]):
        _, _, wm_loss, kl = train_world()
    step, a_loss, c_loss = cfg["prefill"], 0.0, 0.0

    def policy(explore):
        state = {}

        def act(obs):
            with torch.no_grad():
                if not state:
                    state["h"], state["z"] = wm.init(1, device)
                    state["a"] = torch.zeros(1, act_in, device=device)
                e = wm.embed(O(obs).unsqueeze(0))
                state["h"], state["z"], _, _ = wm.observe(state["h"], state["z"], state["a"], e)
                a = actor.act(wm.latent(state["h"], state["z"]), explore)[0]
#@if game == "hc"
                state["a"] = a.unsqueeze(0)
                return a.cpu().numpy()
#@else
                state["a"] = F.one_hot(a, act_in).float().unsqueeze(0)
                return int(a)
#@endif
        return act

    # [PC:ep_loop] episodes
    while step < total_steps:
        # [PC:reset] reset
        s = reset_env(env)
        act = policy(True)
        ep_ret, ep_len = 0.0, 0
        # [PC:t_loop] steps
        while True:
            # [PC:act] act and store
            a = act(s)
            s2, r, terminated, truncated, _ = env.step(a)
            D.add(np.asarray(s), enc_a(a), float(r), terminated, terminated or truncated)
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            # [PC:if_train] every U steps
            if step % cfg["train_every"] == 0:
                # [PC:wm] world model (train_world)
                h0, z0, wm_loss, kl = train_world()
                # [PC:imagine] behavior learning in imagination (train_behavior):
                # [PC:lambda] lambda-returns
                # [PC:critic] critic
                # [PC:actor] actor
                # [PC:target] target
                a_loss, c_loss = train_behavior(h0, z0)
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        if len(rec.returns) % 10 == 0:
            print(f"[dreamer] step={step} ep={len(rec.returns)} return={ep_ret:.1f} wm={wm_loss:.3f} kl={kl:.3f} "
                  f"actor={a_loss:.3f} critic={c_loss:.3f}", flush=True)
    # [PC:final] final evaluation
    rets, succ = [], 0
    for k in range(cfg["eval_episodes"]):
        s, act, ret = reset_env(env, seed + 10_000 + k), policy(False), 0.0
        while True:
            s, r, terminated, truncated, _ = env.step(act(s))
            ret += float(r)
            if terminated or truncated:
                succ += int(is_success(terminated, r))
                break
        rets.append(ret)
    rec.evals.append((step, float(np.mean(rets)), succ / cfg["eval_episodes"]))
    print(f"[eval] mean_return={np.mean(rets):.2f} over {cfg['eval_episodes']} episodes", flush=True)
    env.close()
    torch.save({"wm": wm.state_dict(), "actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== W04, R01~R07 표현 학습 (보상 없음, 손실로 판정)
REPR = BO_UTILS + '''


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
#@if game == "hc"
def make_encoder(obs_dim, latent):
    return nn.Sequential(nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, latent))


def make_decoder(obs_dim, latent):
    return nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, obs_dim))
#@else
def make_encoder(obs_dim, latent):
    return ConvEncoder(latent)


def make_decoder(obs_dim, latent):
    return ConvDecoder(latent)
#@endif
#@if method == "tjepa"


class TemporalContext(nn.Module):
    """legacy J_04: 과거 frame들 → encoder → GRU 마지막 은닉."""

    def __init__(self, latent):
        super().__init__()
        self.encoder, self.gru = ConvEncoder(latent), nn.GRU(latent, latent, batch_first=True)

    def forward(self, clip):
        _, h = self.gru(self.encoder(clip))
        return h[-1]
#@endif
#@if method == "vjepa"


class VideoEncoder(nn.Module):
    """legacy J_07: 3D conv, (B, T, 3, 84, 84) → 벡터."""

    def __init__(self, latent):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(3, 32, (3, 4, 4), (1, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.Conv3d(32, 64, (3, 4, 4), (2, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.Conv3d(64, 64, (3, 4, 4), (2, 2, 2), (1, 1, 1)), nn.ELU(),
                                 nn.AdaptiveAvgPool3d((1, 1, 1)), nn.Flatten(), nn.Linear(64, latent))

    def forward(self, clip):
        return self.net(clip.permute(0, 2, 1, 3, 4))
#@endif


def block_mask(x, size, rng, time_len=None):
    """legacy random_block_mask / tube_mask: 무작위 정사각형(영상이면 연속 time_len frame)을 0으로."""
    y = x.clone()
    H = x.shape[-1]
    for i in range(x.shape[0]):
        top, left = int(rng.integers(0, H - size + 1)), int(rng.integers(0, H - size + 1))
        if time_len is None:
            y[i, :, top:top + size, left:left + size] = 0.0
        else:
            t0 = int(rng.integers(0, x.shape[1] - time_len + 1))
            y[i, t0:t0 + time_len, :, top:top + size, left:left + size] = 0.0
    return y


def ema_update(target, online, tau):
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.mul_(tau).add_((1 - tau) * po)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(frames=600, batch_size=8)
        total_steps = min(total_steps, 300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    obs_dim = env.observation_space.shape[0]
    LAT = cfg["latent"]
    print(f"[run] {name} env={ENV_ID} seed={seed} steps={total_steps} frames={cfg['frames']} out={out_dir}", flush=True)

    # [PC:input] networks
#@if method in ("ae", "mae")
    enc, dec = make_encoder(obs_dim, LAT).to(device), make_decoder(obs_dim, LAT).to(device)
    params = list(enc.parameters()) + list(dec.parameters())
#@elif method == "tjepa"
    online = TemporalContext(LAT).to(device)
    target = ConvEncoder(LAT).to(device)
    target.load_state_dict(online.encoder.state_dict())
    pred = nn.Sequential(nn.Linear(LAT, 128), nn.ELU(), nn.Linear(128, LAT)).to(device)
    params = list(online.parameters()) + list(pred.parameters())
#@else
#@if method == "vjepa"
    online = VideoEncoder(LAT).to(device)
#@else
    online = ConvEncoder(LAT).to(device)
#@endif
    target = copy.deepcopy(online)
#@if method in ("ajepa", "mhjepa")
    n_act = int(env.action_space.n)
    pred = nn.Sequential(nn.Linear(LAT + n_act, 128), nn.ELU(), nn.Linear(128, LAT)).to(device)
#@else
    pred = nn.Sequential(nn.Linear(LAT, 128), nn.ELU(), nn.Linear(128, LAT)).to(device)
#@endif
    params = list(online.parameters()) + list(pred.parameters())
#@endif
#@if method not in ("ae", "mae")
    for p in target.parameters():
        p.requires_grad_(False)
#@endif
    # [PC:params] parameters
    K, B = total_steps, cfg["batch_size"]
    opt = optim.Adam(params, lr=cfg["lr"])
    # [PC:data] random-action data, last 10% held out
    X, A = [], []
    s = reset_env(env, seed)
    for _ in range(cfg["frames"]):
        a = env.action_space.sample()
        X.append(np.asarray(s))
        A.append(a)
        s2, _, terminated, truncated, _ = env.step(a)
        s = reset_env(env) if (terminated or truncated) else s2
    env.close()
    X, A = np.asarray(X), np.asarray(A)
#@if game == "hc"
    n_tr = int(len(X) * 0.9)
    mu, sd = X[:n_tr].mean(0), X[:n_tr].std(0) + 1e-5
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    get = lambda idx: Xt[torch.as_tensor(idx, device=device)]
#@else
    n_tr = int(len(X) * 0.9)
    get = lambda idx: chw(X[idx], device)          # uint8 → [0, 1] CHW (필요할 때만 GPU로)
#@endif
    span = cfg.get("span", 1)                      # 한 표본이 쓰는 연속 frame 수
    tr_idx = np.arange(0, n_tr - span)
    te_idx = np.arange(n_tr, len(X) - span)
    tau = cfg.get("ema", 0.996)
#@if method == "mhjepa"
    w = torch.tensor([1 / (k + 1) for k in range(cfg["horizon"])], device=device)
    w = w / w.sum()
#@endif

    def loss_on(idx, mrng):
        """표본 시작 번호 idx의 손실 (의사코드 forward · loss)."""
#@if method == "ae"
        x = get(idx)
        # 의사코드 forward: reconstruct
        out = dec(enc(x))
        # 의사코드 loss: reconstruction loss
        return F.mse_loss(out, x)
#@elif method == "mae"
        x = get(idx)
        # 의사코드 forward: masked input
        out = dec(enc(block_mask(x, 28, mrng)))
        # 의사코드 loss: reconstruction of the original
        return F.mse_loss(out, x)
#@elif method == "ijepa"
        x = get(idx)
        # 의사코드 forward: context and target latents
        zp = F.layer_norm(pred(online(block_mask(x, 32, mrng))), (LAT,))
        with torch.no_grad():
            zt = F.layer_norm(target(x), (LAT,))
        # 의사코드 loss: latent loss
        return F.smooth_l1_loss(zp, zt)
#@elif method == "tjepa"
        hist = cfg["history"]
        clip = torch.stack([get(idx + k) for k in range(hist)], 1)
        # 의사코드 forward: temporal context → next latent
        zp = F.layer_norm(pred(online(clip)), (LAT,))
        with torch.no_grad():
            zt = F.layer_norm(target(get(idx + hist)), (LAT,))
        # 의사코드 loss: latent loss
        return F.smooth_l1_loss(zp, zt)
#@elif method == "ajepa"
        a = F.one_hot(torch.as_tensor(A[idx], device=device).long(), n_act).float()
        # 의사코드 forward: action-conditioned prediction
        zp = F.layer_norm(pred(torch.cat([online(get(idx)), a], -1)), (LAT,))
        with torch.no_grad():
            zt = F.layer_norm(target(get(idx + 1)), (LAT,))
        # 의사코드 loss: latent loss
        return F.smooth_l1_loss(zp, zt)
#@elif method == "mhjepa"
        z = online(get(idx))
        loss = 0.0
        # 의사코드 forward: chained prediction
        for k in range(cfg["horizon"]):
            a = F.one_hot(torch.as_tensor(A[idx + k], device=device).long(), n_act).float()
            z = pred(torch.cat([z, a], -1))
            with torch.no_grad():
                zt = F.layer_norm(target(get(idx + k + 1)), (LAT,))
            loss = loss + w[k] * F.smooth_l1_loss(F.layer_norm(z, (LAT,)), zt)
        # 의사코드 loss: weighted multi-horizon loss
        return loss
#@else
        clip = torch.stack([get(idx + k) for k in range(cfg["clip"])], 1)
        # 의사코드 forward: tube-masked clip
        zp = F.layer_norm(pred(online(block_mask(clip, 28, mrng, time_len=4))), (LAT,))
        with torch.no_grad():
            zt = F.layer_norm(target(clip), (LAT,))
        # 의사코드 loss: latent loss
        return F.smooth_l1_loss(zp, zt)
#@endif

    def test_loss():
        mrng = np.random.default_rng(12345)        # 같은 가림 위치로 비교
        with torch.no_grad():
            parts = [float(loss_on(te_idx[i:i + B], mrng)) for i in range(0, min(len(te_idx), 20 * B), B)]
        return float(np.mean(parts))

    # [PC:init_eval] initial test loss
    init_loss = test_loss()
    log = [(0, None, init_loss)]
    print(f"[eval] step=0 test_loss={init_loss:.6f}", flush=True)
    # [PC:g_loop] gradient steps
    for k in range(1, K + 1):
        # [PC:batch] minibatch
        idx = rng.choice(tr_idx, size=B)
        # [PC:forward] forward pass (loss_on)
        # [PC:loss] loss
        loss = loss_on(idx, rng)
        # [PC:update] update
        opt.zero_grad()
        loss.backward()
        opt.step()
#@if method not in ("ae", "mae")
#@if method == "tjepa"
        ema_update(target, online.encoder, tau)
#@else
        ema_update(target, online, tau)
#@endif
#@endif
        # [PC:if_eval] periodic test loss
        if k % max(1, K // 10) == 0 or k == K:
            tl = test_loss()
            log.append((k, loss.item(), tl))
            print(f"[eval] step={k} train_loss={loss.item():.6f} test_loss={tl:.6f}", flush=True)
    # [PC:final] final report
    final = log[-1][2]
    summary = dict(name=name, env=ENV_ID, seed=seed, steps=K, frames=len(X), initial_loss=round(init_loss, 6),
                   final_loss=round(final, 6), loss_ratio=round(final / max(init_loss, 1e-12), 4))
#@if method in ("ae", "mae")
    with torch.no_grad():
        mean_img = torch.stack([get(tr_idx[i:i + B]).mean(0) for i in range(0, min(len(tr_idx), 20 * B), B)]).mean(0)
        base = float(np.mean([F.mse_loss(mean_img.expand_as(get(te_idx[i:i + B])), get(te_idx[i:i + B])).item()
                              for i in range(0, min(len(te_idx), 20 * B), B)]))
    summary["baseline_loss"] = round(base, 6)                  # 평균 이미지(상태)로 예측한 손실
#@else
    with torch.no_grad():
#@if method == "vjepa"
        zt = torch.cat([F.layer_norm(target(torch.stack([get(te_idx[i:i + B] + k) for k in range(cfg["clip"])], 1)), (LAT,))
                        for i in range(0, min(len(te_idx), 10 * B), B)])
#@else
        zt = torch.cat([F.layer_norm(target(get(te_idx[i:i + B])), (LAT,)) for i in range(0, min(len(te_idx), 10 * B), B)])
#@endif
    summary["latent_std"] = round(float(zt.std(0).mean()), 4)  # 표본 간 퍼짐: 0에 가까우면 붕괴
#@endif
    summary["wall_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "train_loss", "test_loss"])
        wr.writerows(log)
    finish(out_dir, summary)
'''
