# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-03/04/05/08 추가 모델 템플릿. 문법은 build_single.py와 같다.

# ---------------------------------------------------------------------- 분포형 (QR-DQN · IQN · FQF)
QDIST = '''

# ======================================================================
# 분위수 신경망 (의사코드 Input)
# ======================================================================
class QuantileNet(nn.Module):
    def __init__(self, obs_space, n_actions, hidden, n_quant, n_cos=64):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.n_actions, self.n_quant = n_actions, n_quant
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
#@if mode == "qr"
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions * n_quant))
#@else
        self.register_buffer("k", torch.arange(1, n_cos + 1, dtype=torch.float32))
        self.tau_embed = nn.Sequential(nn.Linear(n_cos, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))
#@endif

    def features(self, x):
        return self.feature(self.enc(x))
#@if mode == "qr"

    def forward(self, x):
        """반환 (batch, N, 행동): 고정 분위수 τ̂_i의 값."""
        return self.head(self.features(x)).view(-1, self.n_quant, self.n_actions)
#@else

    def forward(self, x, taus, f=None):
        """taus (batch, M) → (batch, M, 행동). τ는 cos(π k τ)로 embedding."""
        f = self.features(x) if f is None else f
        e = self.tau_embed(torch.cos(np.pi * taus[..., None] * self.k))
        return self.head(f[:, None, :] * e)
#@endif
#@if mode == "fqf"


class FractionProposal(nn.Module):
    """특징 → 0 = τ_0 < τ_1 < … < τ_N = 1, τ̂_i = (τ_i + τ_{i+1}) / 2, 엔트로피."""

    def __init__(self, hidden, n):
        super().__init__()
        self.lin = nn.Linear(hidden, n)

    def forward(self, f):
        p = F.softmax(self.lin(f), dim=-1)
        taus = torch.cat([torch.zeros_like(p[:, :1]), p.cumsum(-1)], dim=-1)
        tau_hat = (taus[:, :-1] + taus[:, 1:]) / 2
        return taus, tau_hat, -(p * torch.log(p + 1e-8)).sum(-1)
#@endif


def quantile_huber(z, y, taus, kappa):
    """z (B, N) 예측 분위수, y (B, N') 목표 표본, taus (B, N) → 표본별 quantile Huber loss (B)."""
    u = y[:, None, :] - z[:, :, None]
    huber = torch.where(u.abs() <= kappa, 0.5 * u ** 2, kappa * (u.abs() - 0.5 * kappa))
    return ((taus[:, :, None] - (u.detach() < 0).float()).abs() * huber / kappa).sum(1).mean(1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC:input] quantile network
    N, kappa = cfg["n_quant"], cfg["kappa"]
    net = QuantileNet(env.observation_space, n_actions, cfg["hidden"], N).to(device)
#@if mode == "fqf"
    prop = FractionProposal(cfg["hidden"], N).to(device)
    opt_frac = optim.RMSprop(prop.parameters(), lr=cfg["lr_fraction"], alpha=0.95, eps=1e-5)
#@endif
    # [PC:target] target network
    targ = QuantileNet(env.observation_space, n_actions, cfg["hidden"], N).to(device)
    targ.load_state_dict(net.state_dict())
    # [PC:params] parameters
    optimizer = optim.Adam(net.parameters(), lr=cfg["lr"])
    gamma, batch_size, warmup = cfg["gamma"], cfg["batch_size"], cfg["warmup"]
#@if mode == "qr"
    tau_fixed = ((torch.arange(N, dtype=torch.float32, device=device) + 0.5) / N)[None, :]
#@endif

    def q_of(model, x):
#@if mode == "qr"
        return model(x).mean(1)
#@elif mode == "iqn"
        return model(x, torch.rand(x.shape[0], cfg["k_select"], device=device)).mean(1)
#@else
        f = model.features(x)
        taus, tau_hat, _ = prop(f.detach())
        return ((taus[:, 1:] - taus[:, :-1])[..., None] * model(x, tau_hat, f)).sum(1)
#@endif

    # [PC:memory] replay memory
    memory = ReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed)
    # [PC:counters] counters
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    # [PC:eps] epsilon schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_of(net, to_t([s_obs], device)).argmax(1).item())

    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] epsilon-greedy
            if total_step < warmup or random.random() < epsilon:
                a = env.action_space.sample()
            else:
                a = act_greedy(s)
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:store] store
            memory.store(s, a, float(r), s2, d, gamma)
            # [PC:advance] advance
            s = s2
            # [PC:if_update] time to update
            if len(memory) >= batch_size and total_step >= warmup:
                # [PC:for_j] one update per step
                for _ in range(1):
                    # [PC:sample] minibatch
                    batch = memory.sample(batch_size)
                    sb, s2b = to_t(batch["obs"], device), to_t(batch["next_obs"], device)
                    ab = to_t(batch["act"], device, torch.long)
                    rb, db, discb = to_t(batch["rew"], device), to_t(batch["done"], device), to_t(batch["disc"], device)
                    B = len(ab)
                    idx = torch.arange(B, device=device)
                    # [PC:targets] target quantiles
                    with torch.no_grad():
                        a_star = q_of(targ, s2b).argmax(1)
#@if mode == "qr"
                        z_next = targ(s2b)[idx, :, a_star]
#@elif mode == "iqn"
                        z_next = targ(s2b, torch.rand(B, cfg["n_target"], device=device))[idx, :, a_star]
#@else
                        _, tau_hat2, _ = prop(net.features(s2b))
                        z_next = targ(s2b, tau_hat2)[idx, :, a_star]
#@endif
                        y = rb[:, None] + (discb * (1 - db))[:, None] * z_next
#@if mode == "qr"
                    taus = tau_fixed.expand(B, N)
                    z = net(sb)[idx, :, ab]
#@elif mode == "iqn"
                    taus = torch.rand(B, N, device=device)
                    z = net(sb, taus)[idx, :, ab]
#@else
                    f = net.features(sb)
                    taus_all, taus, entropy = prop(f.detach())
                    z = net(sb, taus.detach(), f)[idx, :, ab]
#@endif
                    loss = quantile_huber(z, y, taus.detach(), kappa).mean()
                    # [PC:reset_grad] reset gradient
                    optimizer.zero_grad()
                    # [PC:grad_step] quantile Huber step
                    loss.backward()
                    optimizer.step()
#@if mode == "fqf"
                    # [PC:fraction_step] fraction proposal step (1-Wasserstein gradient)
                    with torch.no_grad():
                        fd = net.features(sb)
                        z_edge = net(sb, taus_all[:, 1:-1].detach(), fd)[idx, :, ab]
                        z_hat = net(sb, taus.detach(), fd)[idx, :, ab]
                        grad_w1 = 2 * z_edge - z_hat[:, :-1] - z_hat[:, 1:]
                    frac_loss = (grad_w1 * taus_all[:, 1:-1]).sum(1).mean() - cfg["entropy_weight"] * entropy.mean()
                    opt_frac.zero_grad()
                    frac_loss.backward()
                    opt_frac.step()
#@endif
                    update_cnt += 1
                    # [PC:if_target] hard update period
                    if update_cnt % policy_update_freq == 0:
                        # [PC:target_update] hard target update
                        targ.load_state_dict(net.state_dict())
                    # [PC:update_eps] decay epsilon
                    epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ---------------------------------------------------------------------- SAC 2018 (V-network)
SAC18 = '''


class VNet(nn.Module):
    """상태 가치 V(s; ψ)."""

    def __init__(self, obs_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.body(self.enc(x)).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    act_dim = int(env.action_space.shape[0])
    low, high = env.action_space.low, env.action_space.high
    to_env = lambda a: (low + (a + 1.0) * 0.5 * (high - low)).astype(np.float32)
    H = cfg["hidden"]

    # [PC:input] actor, twin critics, state value
    actor = Actor(env.observation_space, act_dim, H).to(device)
    critics = nn.ModuleList([Critic(env.observation_space, act_dim, H) for _ in range(2)]).to(device)
    vnet = VNet(env.observation_space, H).to(device)
    # [PC:target] target value network
    vnet_targ = VNet(env.observation_space, H).to(device)
    vnet_targ.load_state_dict(vnet.state_dict())
    # [PC:params] parameters (fixed temperature)
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_critic = optim.Adam(critics.parameters(), lr=cfg["lr_critic"])
    opt_v = optim.Adam(vnet.parameters(), lr=cfg["lr_critic"])
    gamma, tau, batch_size, warmup, alpha = cfg["gamma"], cfg["tau"], cfg["batch_size"], cfg["warmup"], cfg["alpha"]
    # [PC:memory] replay memory
    memory = ReplayBuffer(env.observation_space, (act_dim,), np.float32, cfg["buffer_size"], gamma, seed)
    # [PC:counters] counters
    total_step = 0
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    rng = np.random.default_rng(seed + 11)

    @torch.no_grad()
    def act_greedy(s_obs):
        return to_env(actor(to_t([s_obs], device))[2][0].cpu().numpy())

    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] random during warm-up, else sample from π
            if total_step < warmup:
                a = rng.uniform(-1.0, 1.0, act_dim).astype(np.float32)
            else:
                with torch.no_grad():
                    a = actor(to_t([s], device))[0][0].cpu().numpy()
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:store] store
            memory.store(s, a, float(r), s2, d, gamma)
            # [PC:advance] advance
            s = s2
            # [PC:if_update] time to update
            if len(memory) >= batch_size and total_step > warmup:
                # [PC:for_j] one update per step
                for _ in range(1):
                    # [PC:sample] minibatch
                    b = memory.sample(batch_size)
                    s_, a_, s2_ = to_t(b["obs"], device), to_t(b["act"], device), to_t(b["next_obs"], device)
                    r_, d_, disc_ = to_t(b["rew"], device), to_t(b["done"], device), to_t(b["disc"], device)
                    # [PC:targets] Q and V targets
                    with torch.no_grad():
                        y_q = r_ + disc_ * (1 - d_) * vnet_targ(s2_)
                        a_new, logp, _ = actor(s_)
                        y_v = torch.min(*[c(s_, a_new) for c in critics]) - alpha * logp
                    # [PC:reset_grad] reset gradients
                    opt_critic.zero_grad()
                    opt_v.zero_grad()
                    # [PC:critic_update] critics and value network
                    loss_q = sum(((c(s_, a_) - y_q) ** 2).mean() for c in critics)
                    loss_v = ((vnet(s_) - y_v) ** 2).mean()
                    (loss_q + loss_v).backward()
                    opt_critic.step()
                    opt_v.step()
                    # [PC:actor_update] actor
                    a_pi, logp_pi, _ = actor(s_)
                    loss_actor = (alpha * logp_pi - critics[0](s_, a_pi)).mean()
                    opt_actor.zero_grad()
                    loss_actor.backward()
                    opt_actor.step()
                    # [PC:soft_update] soft update of the target value network
                    with torch.no_grad():
                        for t_p, p in zip(vnet_targ.parameters(), vnet.parameters()):
                            t_p.mul_(1 - tau).add_(p, alpha=tau)
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save({"actor": actor.state_dict(), "critics": critics.state_dict(), "v": vnet.state_dict()},
               os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ---------------------------------------------------------------------- TNPG · TRPO (on-policy 템플릿 뒤에 붙음)
NPG_LOOP = '''    L, lam, delta = cfg["rollout_len"], cfg["gae_lambda"], cfg["max_kl"]
    params = list(actor.parameters())

    def flat_grad(y, create_graph=False):
        g = torch.autograd.grad(y, params, create_graph=create_graph, retain_graph=True)
        return torch.cat([x.reshape(-1) for x in g])

    def get_flat():
        return torch.cat([p.data.reshape(-1) for p in params])

    def set_flat(v):
        i = 0
        for p in params:
            n = p.numel()
            p.data.copy_(v[i:i + n].view_as(p))
            i += n

    def conjugate_gradient(Avp, b, iters):
        x, r = torch.zeros_like(b), b.clone()
        p, rr = r.clone(), r @ r
        for _ in range(iters):
            Ap = Avp(p)
            alpha_cg = rr / (p @ Ap + 1e-10)
            x += alpha_cg * p
            r -= alpha_cg * Ap
            rr_new = r @ r
            if rr_new < 1e-10:
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
        return x

    # [PC:memory] rollout storage
    rollout = []                                  # (s, a, r, s', terminated, episode_end)
    # [PC:counters] counters
    total_step = 0
    s, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0
    rng = np.random.default_rng(seed)
    # [PC:ep_loop] while budget remains
    while total_step < total_steps:
        # [PC:t_loop] collect a rollout
        for _ in range(L):
            # [PC:select] sample action
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC:execute] execute, observe, store
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            done = terminated or truncated
            rollout.append((s, a, float(r), s2, float(terminated), done))
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            s = s2
            # [PC:reset] reset at episode end
            if done:
                rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
                s, _ = env.reset()
                ep_return, ep_len = 0.0, 0
            if total_step >= next_eval:
                rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
                next_eval += cfg["eval_interval"]
        # [PC:targets] GAE and returns; π_old
        os_, as_, rs, s2s, ts, es = zip(*rollout)
        sb, s2b, ab = to_t(os_, device), to_t(s2s, device), to_t(np.asarray(as_), device, act_dtype)
        with torch.no_grad():
            v, v2 = critic(sb).cpu().numpy(), critic(s2b).cpu().numpy()
            d_now = actor.dist(sb)
            logp_old = actor.log_prob(d_now, ab)
#@if game in ("mcc", "ip", "hc")
            d_old = Normal(d_now.loc.clone(), d_now.scale.clone())
#@else
            d_old = Categorical(logits=d_now.logits.clone())
#@endif
        adv, ret = compute_returns(rs, ts, es, v, v2, gamma, lam)
        adv, ret = to_t(adv, device), to_t(ret, device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        def surrogate():
            return (actor.log_prob(actor.dist(sb), ab) - logp_old).exp().mul(adv).mean()

        def mean_kl():
            kl = kl_divergence(d_old, actor.dist(sb))
#@if game in ("mcc", "ip", "hc")
            return kl.sum(-1).mean()
#@else
            return kl.mean()
#@endif

        # [PC:for_j] policy gradient of the surrogate
        L0 = surrogate()
        g = flat_grad(L0).detach()
        # [PC:actor_update] natural gradient step
        def fvp(vec):
            gk = flat_grad(mean_kl(), create_graph=True)
            return flat_grad((gk * vec).sum()).detach() + cfg["damping"] * vec

        x = conjugate_gradient(fvp, g, cfg["cg_iters"])
        step = torch.sqrt(2 * delta / ((x * fvp(x)).sum() + 1e-10)) * x
        old = get_flat()
#@if method == "trpo"
        for k in range(cfg["ls_steps"]):
            set_flat(old + (cfg["ls_ratio"] ** k) * step)
            with torch.no_grad():
                if mean_kl() <= delta and surrogate() > L0:
                    break
        else:
            set_flat(old)
#@else
        set_flat(old + step)
#@endif
        # [PC:critic_update] critic regression
        for _ in range(cfg["critic_epochs"]):
            for idx in np.array_split(rng.permutation(len(rollout)), max(len(rollout) // cfg["minibatch"], 1)):
                idx = torch.as_tensor(idx, device=device)
                step_opt(opt_critic, critic, ((critic(sb[idx]) - ret[idx]) ** 2).mean())
        # [PC:end_for_j] clear rollout
        rollout = []
'''

# ---------------------------------------------------------------------- on-policy 추가 신경망 (ICM, RND, 판별기)
ONP_EXTRA_NETS = '''
#@if intrinsic == "icm"


class ICM(nn.Module):
    """Intrinsic Curiosity Module: 특징 φ, 역모델 g(φ(s), φ(s')) → a, 순모델 f(φ(s), a) → φ(s')."""

    def __init__(self, obs_space, act_space, hidden, feat=64):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.discrete = isinstance(act_space, gym.spaces.Discrete)
        self.act_dim = int(act_space.n) if self.discrete else int(act_space.shape[0])
        self.phi = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, feat))
        self.inverse = nn.Sequential(nn.Linear(2 * feat, hidden), nn.ReLU(), nn.Linear(hidden, self.act_dim))
        self.forward_model = nn.Sequential(nn.Linear(feat + self.act_dim, hidden), nn.ReLU(), nn.Linear(hidden, feat))

    def errors(self, s, a, s2):
        f1, f2 = self.phi(self.enc(s)), self.phi(self.enc(s2))
        a_in = F.one_hot(a.long(), self.act_dim).float() if self.discrete else a
        fwd = 0.5 * ((self.forward_model(torch.cat([f1, a_in], -1)) - f2.detach()) ** 2).sum(-1)
        out = self.inverse(torch.cat([f1, f2], -1))
        inv = F.cross_entropy(out, a.long(), reduction="none") if self.discrete else ((out - a) ** 2).sum(-1)
        return fwd, inv
#@elif intrinsic == "rnd"


class RND(nn.Module):
    """Random Network Distillation: 고정된 무작위 목표망 f, 예측망 f̂."""

    def __init__(self, obs_space, hidden, out=64):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        make = lambda: nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, out))
        self.target, self.predictor = make(), make()
        for p in self.target.parameters():
            p.requires_grad = False

    def error(self, s2):
        x = self.enc(s2)
        return ((self.predictor(x) - self.target(x)) ** 2).sum(-1)
#@endif
#@if adv != "none"


class Discriminator(nn.Module):
#@if adv in ("gail", "vail")
    """판별기 D(s, a): logit > 0 이면 전문가 쪽."""
#@elif adv == "eairl"
    """EAIRL 판별기: f(s, a, s') = g(s) + γ Φ(s') − Φ(s) (Φ = empowerment 추정, 판별기 손실로는 갱신 안 함),
    logit = f − log π(a | s).  empowerment: 역모형 q(a | s, s'), source 정책 w(a | s), Φ(s) (변분 정보 최대화)."""
#@else
    """AIRL 판별기: f(s, a, s') = g(s) + γ h(s') − h(s),  logit = f − log π(a | s)."""
#@endif

    def __init__(self, obs_space, act_dim, hidden, gamma, z_dim=16):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        o, self.gamma = self.enc.out_dim, gamma
        mlp = lambda i, out: nn.Sequential(nn.Linear(i, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
#@if adv == "gail"
        self.net = mlp(o + act_dim, 1)
#@elif adv == "vail"
        self.encoder = mlp(o + act_dim, 2 * z_dim)
        self.head = nn.Linear(z_dim, 1)
#@elif adv == "airl"
        self.g, self.h = mlp(o, 1), mlp(o, 1)
#@elif adv == "eairl"
        self.g, self.phi = mlp(o, 1), mlp(o, 1)
        self.q_inv, self.w_src = mlp(2 * o, act_dim), mlp(o, act_dim)                # 평균만 학습, 표준편차 고정
        self.act_std = 0.5
#@else
        self.g_encoder, self.g_head, self.h = mlp(o, 2 * z_dim), nn.Linear(z_dim, 1), mlp(o, 1)
#@endif

#@if adv in ("vail", "vairl")
    @staticmethod
    def bottleneck(stats, sample):
        mu, log_std = stats.chunk(2, -1)
        log_std = log_std.clamp(-5, 2)
        z = mu + log_std.exp() * torch.randn_like(mu) if sample else mu
        kl = 0.5 * (mu ** 2 + (2 * log_std).exp() - 2 * log_std - 1).sum(-1)
        return z, kl

#@endif
    def logits(self, s, a, s2, done, logp, sample=True):
        """반환: (logit, KL). KL은 정보 병목이 없으면 0."""
        x, x2 = self.enc(s), self.enc(s2)
        kl = torch.zeros(len(s), device=s.device)
#@if adv == "gail"
        return self.net(torch.cat([x, a], -1)).squeeze(-1), kl
#@elif adv == "vail"
        z, kl = self.bottleneck(self.encoder(torch.cat([x, a], -1)), sample)
        return self.head(z).squeeze(-1), kl
#@elif adv == "airl"
        f = self.g(x).squeeze(-1) + self.gamma * (1 - done) * self.h(x2).squeeze(-1) - self.h(x).squeeze(-1)
        return f - logp, kl
#@elif adv == "eairl"
        with torch.no_grad():
            p1, p0 = self.phi(x2).squeeze(-1), self.phi(x).squeeze(-1)
        f = self.g(x).squeeze(-1) + self.gamma * (1 - done) * p1 - p0
        return f - logp, kl
#@else
        z, kl = self.bottleneck(self.g_encoder(x), sample)
        f = self.g_head(z).squeeze(-1) + self.gamma * (1 - done) * self.h(x2).squeeze(-1) - self.h(x).squeeze(-1)
        return f - logp, kl
#@endif
#@if adv == "eairl"

    def info_loss(self, s, a, s2):
        """L_I = (log q(a | s, s') − log w(a | s) − Φ(s))²  (Φ·w 갱신)  +  역모형 음의 log-likelihood (q 갱신)."""
        x, x2 = self.enc(s), self.enc(s2)
        lq = torch.distributions.Normal(self.q_inv(torch.cat([x, x2], -1)), self.act_std).log_prob(a).sum(-1)
        lw = torch.distributions.Normal(self.w_src(x), self.act_std).log_prob(a).sum(-1)
        li = (lq.detach() - lw - self.phi(x).squeeze(-1)) ** 2
        return li, -lq
#@endif
#@endif
'''

# PPO 루프에 끼우는 블록
PPO_PRE = '''#@if adv != "none"
    # [PC:demo] expert demonstrations
    demos = generate_demo(cfg["demo_episodes"], seed, "v_gt0")
    dm_s, dm_s2 = to_t([x[0] for x in demos], device), to_t([x[3] for x in demos], device)
    dm_a, dm_d = to_t(np.asarray([x[1] for x in demos]), device), to_t([x[4] for x in demos], device)
    disc = Discriminator(env.observation_space, int(env.action_space.shape[0]), cfg["hidden_disc"], gamma).to(device)
    opt_disc = optim.Adam(disc.parameters(), lr=cfg["lr_disc"])
    beta_ib = 0.0                                 # 정보 병목 β (VAIL·VAIRL)
#@endif
#@if intrinsic == "icm"
    icm = ICM(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    opt_icm = optim.Adam(icm.parameters(), lr=cfg["lr_intrinsic"])
#@elif intrinsic == "rnd"
    rnd = RND(env.observation_space, cfg["hidden"]).to(device)
    opt_rnd = optim.Adam(rnd.predictor.parameters(), lr=cfg["lr_intrinsic"])
    int_var = 1.0                                 # 내적 보상의 이동 분산 (정규화용)
#@endif
'''
PPO_MID = '''#@if intrinsic == "icm"
        # [PC:intrinsic] intrinsic reward from the ICM forward-model error
        with torch.no_grad():
            r_int = icm.errors(sb, ab, s2b)[0].cpu().numpy()
        rs = np.asarray(rs) + cfg["int_coef"] * r_int
#@elif intrinsic == "rnd"
        # [PC:intrinsic] intrinsic reward from the RND prediction error (normalized)
        with torch.no_grad():
            r_int = rnd.error(s2b).cpu().numpy()
        int_var = 0.99 * int_var + 0.01 * float(r_int.var() + 1e-8)
        rs = np.asarray(rs) + cfg["int_coef"] * r_int / np.sqrt(int_var)
#@endif
#@if adv != "none"
        # [PC:disc] discriminator update (expert = 1, policy = 0)
        db_ = to_t(ts, device)
        for _ in range(cfg["disc_steps"]):
            ei = torch.as_tensor(rng.integers(0, len(dm_s), cfg["disc_batch"]), device=device)
            pi_ = torch.as_tensor(rng.integers(0, len(sb), cfg["disc_batch"]), device=device)
            with torch.no_grad():
                lp_e = actor.log_prob(actor.dist(dm_s[ei]), dm_a[ei])
            le, kl_e = disc.logits(dm_s[ei], dm_a[ei], dm_s2[ei], dm_d[ei], lp_e)
            lpol, kl_p = disc.logits(sb[pi_], ab[pi_], s2b[pi_], db_[pi_], logp_old[pi_])
            loss_d = F.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + \\
                F.binary_cross_entropy_with_logits(lpol, torch.zeros_like(lpol))
#@if adv == "eairl"
            li, nll_q = disc.info_loss(sb[pi_], ab[pi_], s2b[pi_])
            loss_d = loss_d + (li + nll_q).mean()                                # empowerment (변분 정보 최대화)
#@endif
#@if adv in ("vail", "vairl")
            kl_mean = 0.5 * (kl_e.mean() + kl_p.mean())
            loss_d = loss_d + beta_ib * (kl_mean - cfg["info_constraint"])
            beta_ib = max(0.0, beta_ib + cfg["beta_step"] * (float(kl_mean) - cfg["info_constraint"]))
#@endif
            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()
#@endif
'''
PPO_REWARD = '''#@if adv in ("gail", "vail")
            rs = F.softplus(disc.logits(sb, ab, s2b, to_t(ts, device), logp_old, sample=False)[0]).cpu().numpy()   # −log(1 − D)
#@elif adv in ("airl", "vairl")
            rs = disc.logits(sb, ab, s2b, to_t(ts, device), logp_old, sample=False)[0].cpu().numpy()             # f − log π
#@elif adv == "eairl"
            rs = (disc.logits(sb, ab, s2b, to_t(ts, device), logp_old, sample=False)[0]
                  - cfg["lambda_info"] * disc.info_loss(sb, ab, s2b)[0]).cpu().numpy()                   # f − log π − λ_I L_I
#@endif
'''
PPO_ICM_UPDATE = '''#@if intrinsic == "icm"
                # [PC:icm_update] ICM update
                fwd_e, inv_e = icm.errors(sb[idx], ab[idx], s2b[idx])
                loss_icm = ((1 - cfg["icm_beta"]) * inv_e + cfg["icm_beta"] * fwd_e).mean()
                opt_icm.zero_grad()
                loss_icm.backward()
                opt_icm.step()
#@elif intrinsic == "rnd"
                # [PC:icm_update] predictor update
                loss_rnd = rnd.error(s2b[idx]).mean()
                opt_rnd.zero_grad()
                loss_rnd.backward()
                opt_rnd.step()
#@endif
'''

# ---------------------------------------------------------------------- BC · DAgger
BCIL = '''

# ======================================================================
# 전문가와 정책 (의사코드 Input · Expert)
# ======================================================================
#@if game == "fl"
def optimal_policy_fl(env, gamma=0.99, theta=1e-10):
    """의사코드 밖: 전문가 = 모델(P)로 구한 최적 정책 (value iteration)."""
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
class Policy(nn.Module):
    def __init__(self, obs_space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.discrete = isinstance(act_space, gym.spaces.Discrete)
        out = int(act_space.n) if self.discrete else int(act_space.shape[0])
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        h = self.body(self.enc(x))
        return h if self.discrete else torch.tanh(h)


# ======================================================================
# train(): 의사코드 순서 (예산 = BC epoch 수 / DAgger 반복 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)

    # [PC:input] policy
    pi = Policy(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    # [PC:params] parameters
    opt = optim.Adam(pi.parameters(), lr=cfg["lr"])
    B = cfg["batch_size"]

    @torch.no_grad()
    def act_greedy(s_obs):
        out = pi(to_t([s_obs], device))[0]
        return int(out.argmax()) if discrete else out.cpu().numpy().astype(np.float32)

    def loss_of(S, A):
        out = pi(S)
        return F.cross_entropy(out, A.long()) if discrete else ((out - A) ** 2).sum(-1).mean()

    def run_episodes(policy, n, label=False, start_seed=None):
        states, total = [], 0
        for k in range(n):
            s, _ = env.reset(seed=None if start_seed is None else start_seed + k)
            ret, length = 0.0, 0
            while True:
                states.append(s)
                s, r, terminated, truncated, _ = env.step(policy(s))
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return states

    # [PC:expert] expert policy
#@if game == "fl"
    pi_star = optimal_policy_fl(env)
    expert = lambda s: int(pi_star[s])
#@else
    expert = lambda s: np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)
#@endif
    # [PC:collect] expert demonstrations
    S = run_episodes(expert, cfg["expert_episodes"], start_seed=seed + 20_000)
    A = [expert(s) for s in S]
#@if method == "bc"
    St, At = to_t(S, device), to_t(np.asarray(A), device)
    # [PC:ep_loop] epochs
    for epoch in range(1, total_steps + 1):
        # [PC:for_j] minibatches
        for idx in np.array_split(rng.permutation(len(S)), max(len(S) // B, 1)):
            idx = torch.as_tensor(idx, device=device)
            # [PC:loss] supervised loss
            loss = loss_of(St[idx], At[idx])
            # [PC:grad] gradient step
            opt.zero_grad()
            loss.backward()
            opt.step()
#@else
    # [PC:iter] DAgger iterations
    for i in range(1, total_steps + 1):
        # [PC:train] train on the aggregated data
        St, At = to_t(S, device), to_t(np.asarray(A), device)
        for _ in range(cfg["epochs"]):
            for idx in np.array_split(rng.permutation(len(S)), max(len(S) // B, 1)):
                idx = torch.as_tensor(idx, device=device)
                loss = loss_of(St[idx], At[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        # [PC:rollout] run the mixed policy
        beta = cfg["beta_decay"] ** i
        mixed = lambda s: expert(s) if rng.random() < beta else act_greedy(s)
        visited = run_episodes(mixed, cfg["episodes_per_iter"], label=True)
        # [PC:label] expert labels and aggregation
        S += visited
        A += [expert(s) for s in visited]
        print(f"[iter {i}] dataset={len(S)} beta={beta:.3f} loss={float(loss):.5f}", flush=True)
#@endif
    # [PC:evaluate] evaluation episodes (judgment)
    run_episodes(act_greedy, cfg["eval_runs"], label=True, start_seed=seed + 10_000)
    env.close()
    torch.save(pi.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ---------------------------------------------------------------------- SQIL
SQIL = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC:input] soft Q-network
    q = QNet(env.observation_space, n_actions, cfg["hidden"]).to(device)
    # [PC:target] target network
    q_targ = QNet(env.observation_space, n_actions, cfg["hidden"]).to(device)
    q_targ.load_state_dict(q.state_dict())
    # [PC:params] parameters
    optimizer = optim.Adam(q.parameters(), lr=cfg["lr"])
    gamma, batch_size, warmup, alpha = cfg["gamma"], cfg["batch_size"], cfg["warmup"], cfg["alpha"]
    # [PC:memory] demonstration buffer (r = 1) and agent buffer
    demos = generate_demo(cfg["demo_episodes"], seed, cfg["demo_variant"])
    demo_mem = ReplayBuffer(env.observation_space, (), np.int64, len(demos), gamma, seed + 3)
    for (o, a_, r_, o2, d_, end) in demos:
        demo_mem.store(o, a_, 1.0, o2, d_, gamma)
    agent_mem = ReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed)
    # [PC:counters] counters
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC:trial] episode length
    T = env.spec.max_episode_steps

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_values(q, to_t([s_obs], device)).argmax(1).item())

    @torch.no_grad()
    def act_soft(s_obs):
        p = F.softmax(q_values(q, to_t([s_obs], device))[0] / alpha, dim=-1)
        return int(torch.multinomial(p, 1).item())

    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] sample from softmax(Q / α)
            a = env.action_space.sample() if total_step < warmup else act_soft(s)
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:store] store with reward 0
            agent_mem.store(s, a, 0.0, s2, d, gamma)
            # [PC:advance] advance
            s = s2
            # [PC:if_update] time to update
            if len(agent_mem) >= batch_size // 2 and total_step >= warmup:
                # [PC:for_j] one update per step
                for _ in range(1):
                    # [PC:sample] half demonstrations, half agent
                    b1, b2 = demo_mem.sample(batch_size // 2), agent_mem.sample(batch_size // 2)
                    cat = lambda k, dt=torch.float32: to_t(np.concatenate([b1[k], b2[k]]), device, dt)
                    sb, s2b, ab = cat("obs"), cat("next_obs"), cat("act", torch.long)
                    rb, db, discb = cat("rew"), cat("done"), cat("disc")
                    # [PC:targets] soft Bellman target
                    with torch.no_grad():
                        v_next = alpha * torch.logsumexp(q_values(q_targ, s2b) / alpha, dim=1)
                        y = rb + discb * (1 - db) * v_next
                    loss = F.smooth_l1_loss(q_values(q, sb).gather(1, ab[:, None]).squeeze(1), y)
                    # [PC:reset_grad] reset gradient
                    optimizer.zero_grad()
                    # [PC:grad_step] gradient step
                    loss.backward()
                    optimizer.step()
                    update_cnt += 1
                    # [PC:if_target] hard update period
                    if update_cnt % policy_update_freq == 0:
                        # [PC:target_update] hard target update
                        q_targ.load_state_dict(q.state_dict())
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ---------------------------------------------------------------------- 역강화학습 (표 기반, numpy)
IRL = '''

# ======================================================================
# train(): 의사코드 순서 (예산 = 반복 수 K)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)

    # [PC:input] model, features and demonstrations
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    Pm = np.zeros((nS, nA, nS))                   # p(s' | s, a)
    terminal = np.zeros(nS)
    for s in range(nS):
        for a in range(nA):
            for p, s2, r, d in P[s][a]:
                Pm[s, a, s2] += p
                terminal[s2] = max(terminal[s2], float(d))
    feat = np.eye(nS)                             # one-hot features; reward on the arrived state

    def greedy_policy(reward, gamma=0.99, iters=1000):
        V = np.zeros(nS)
        for _ in range(iters):
            Q = Pm @ (reward + gamma * (1 - terminal) * V)
            V = Q.max(1)
        return Q.argmax(1)

    def rollout(policy_fn, start_seed):
        s, _ = env.reset(seed=start_seed)
        arrived = []
        while True:
            s, r, terminated, truncated, _ = env.step(policy_fn(s))
            arrived.append(s)
            if terminated or truncated:
                return arrived, terminated, r

    true_r = np.zeros(nS)
    true_r[nS - 1] = 1.0                          # 전문가 정책을 만들 때만 쓰는 실제 보상 (목표 칸)
    pi_star = greedy_policy(true_r)
    demos = [rollout(lambda s: int(pi_star[s]), seed + 20_000 + k)[0] for k in range(cfg["expert_episodes"])]
    # [PC:params] parameters
    eta, K = cfg["eta"], budget
#@if method == "maxent"
    H = cfg["horizon"]
#@elif method == "mce"
    gamma = cfg["gamma"]
#@else
    N_base, lam = cfg["baseline_trajectories"], cfg["l1"]
#@endif
    # [PC:expert] expert statistics
#@if method == "maxent"
    mu_E = np.mean([feat[traj].sum(0) for traj in demos], axis=0)
#@elif method == "mce"
    mu_E = np.mean([sum(gamma ** t * feat[s] for t, s in enumerate(traj)) for traj in demos], axis=0)
#@else
    f_E = np.mean([feat[traj].sum(0) for traj in demos], axis=0)
    base = [rollout(lambda s: int(rng.integers(nA)), seed + 30_000 + k)[0] for k in range(N_base)]
    f_base = np.array([feat[traj].sum(0) for traj in base])
#@endif
    theta = np.zeros(nS)
    start = np.zeros(nS)
    start[0] = 1.0
    # [PC:iter] iterations
    for k in range(1, K + 1):
        r_th = feat @ theta
#@if method == "maxent"
        # [PC:backward] finite-horizon soft backward pass
        V = np.zeros(nS)
        pis = []
        for t in range(H):
            Q = Pm @ (r_th + (1 - terminal) * V)
            V = np.logaddexp.reduce(Q, axis=1)
            pis.append(np.exp(Q - V[:, None]))
        pis = pis[::-1]
        # [PC:forward] forward pass: expected visitation
        D, mu = start.copy(), np.zeros(nS)
        for t in range(H):
            arrive = np.einsum("s,sa,sat->t", D, pis[t], Pm)
            mu += arrive
            D = arrive * (1 - terminal)
        # [PC:grad] gradient step
        theta += eta * (mu_E - mu)
#@elif method == "mce"
        # [PC:backward] discounted soft value iteration
        V = np.zeros(nS)
        for _ in range(cfg["soft_iters"]):
            Q = Pm @ (r_th + gamma * (1 - terminal) * V)
            V_new = np.logaddexp.reduce(Q, axis=1)
            if np.max(np.abs(V_new - V)) < 1e-8:
                V = V_new
                break
            V = V_new
        pi = np.exp(Q - V[:, None])
        # [PC:forward] discounted visitation
        D, mu = start.copy(), np.zeros(nS)
        for t in range(cfg["visit_steps"]):
            arrive = np.einsum("s,sa,sat->t", D, pi, Pm)
            mu += gamma ** t * arrive
            D = arrive * (1 - terminal)
        # [PC:grad] gradient step
        theta += eta * (mu_E - mu)
#@else
        # [PC:backward] importance weights of the baseline trajectories
        logits = f_base @ theta
        w = np.exp(logits - logits.max())
        w /= w.sum()
        # [PC:forward] weighted feature counts
        f_hat = w @ f_base
        # [PC:grad] gradient step with L1 regularization
        theta += eta * (f_E - f_hat - lam * np.sign(theta))
#@endif
    # [PC:evaluate] greedy policy on the learned reward, 100 episodes
    r_learned = feat @ theta
    r_plan = r_learned - r_learned[terminal == 0].max()   # 보상은 상수 차이까지만 정해짐: 비종료 상태 ≤ 0 (제자리 반복 이득 제거)
    policy = greedy_policy(r_plan)
    total = 0
    for i in range(cfg["eval_runs"]):
        arrived, terminated, r = rollout(lambda s: int(policy[s]), seed + 10_000 + i)
        total += len(arrived)
        rec.episode(total, float(r), len(arrived), is_success(terminated, r))
    side = int(round(nS ** 0.5))
    print("learned reward:\\n" + np.array2string((feat @ theta).reshape(side, side), precision=2), flush=True)
    np.save(os.path.join(out_dir, "reward.npy"), feat @ theta)
    env.close()
    rec.close()
'''
