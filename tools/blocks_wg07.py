# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-07 (다중 에이전트) 블록. 환경 = MPE2 simple_spread_v4 (에이전트 3, 25 step, 시간 절단만, 보상은 에이전트마다).
# 팀 반환 = episode 동안 모든 에이전트 보상의 합 (기록·판정용). 예산 --steps = 결합(joint) 환경 step 수.

MA_UTILS = '''

# ======================================================================
# 다중 에이전트 환경 도구 (의사코드 밖): 결합 관측·보상·전역 상태
# ======================================================================
def reset_all(env, seed=None):
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    ag = env.possible_agents
    return np.stack([obs[a] for a in ag]).astype(np.float32), np.asarray(env.state(), dtype=np.float32)


def step_all(env, acts):
    """acts: 에이전트 순서의 행동 목록 → (관측 (n, d), 보상 (n,), terminated, truncated, 전역 상태)."""
    ag = env.possible_agents
    o, r, te, tr, _ = env.step({a: acts[i] for i, a in enumerate(ag)})
    obs = np.stack([o[a] for a in ag]).astype(np.float32)
    rew = np.asarray([r[a] for a in ag], dtype=np.float32)
    return obs, rew, any(te[a] for a in ag), any(tr[a] for a in ag), np.asarray(env.state(), dtype=np.float32)


def mlp(i, o, hidden, out_act=None):
    layers = [nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o)]
    return nn.Sequential(*layers, *([out_act] if out_act is not None else []))
'''

# ====================================================================== 가치 기반 (IQL, MA-DQN, VDN, QMIX)
MA_VALUE = MA_UTILS + '''
#@if mode == "qmix"


class Mixer(nn.Module):
    """QMIX: hypernetwork가 전역 상태 s로 혼합 가중치를 만든다 (가중치 ≥ 0 → 단조)."""

    def __init__(self, n, state_dim, embed):
        super().__init__()
        self.n, self.e = n, embed
        self.w1, self.b1 = nn.Linear(state_dim, n * embed), nn.Linear(state_dim, embed)
        self.w2 = nn.Linear(state_dim, embed)
        self.b2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):
        w1 = torch.abs(self.w1(s)).view(-1, self.n, self.e)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.b1(s))
        return (h * torch.abs(self.w2(s))).sum(-1) + self.b2(s).squeeze(-1)
#@endif


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=200, eps_decay=1000)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od, sd = o.shape[0], o.shape[1], s.shape[0]
    A = int(env.action_space(env.possible_agents[0]).n)
    eye = torch.eye(n, device=device)
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)

    # [PC:input] networks
#@if mode == "iql"
    qs = nn.ModuleList([mlp(od, A, cfg["hidden"]) for _ in range(n)]).to(device)

    def q_all(net, O):                             # O (B, n, d) → (B, n, A), 에이전트마다 따로
        return torch.stack([net[i](O[:, i]) for i in range(n)], 1)
#@else
    qs = mlp(od + n, A, cfg["hidden"]).to(device)

    def q_all(net, O):                             # 공유 신경망 + 에이전트 id
        return net(torch.cat([O, eye.expand(O.shape[0], n, n)], -1))
#@endif
    q_targ = copy.deepcopy(qs)
    params = list(qs.parameters())
#@if mode == "qmix"
    mixer = Mixer(n, sd, cfg["mix_embed"]).to(device)
    mixer_targ = copy.deepcopy(mixer)
    params += list(mixer.parameters())
#@endif
    opt = optim.Adam(params, lr=cfg["lr"])
    # [PC:params] parameters
    cap, B, gamma = cfg["buffer_size"], cfg["batch_size"], cfg["gamma"]
    buf = {"o": np.zeros((cap, n, od), np.float32), "a": np.zeros((cap, n), np.int64), "r": np.zeros((cap, n), np.float32),
           "o2": np.zeros((cap, n, od), np.float32), "s": np.zeros((cap, sd), np.float32), "s2": np.zeros((cap, sd), np.float32),
           "d": np.zeros(cap, np.float32)}
    ptr = size = step = 0
    loss = torch.zeros(())
    first = True
    # [PC:ep_loop] episodes
    while step < total_steps:
        # [PC:reset] reset
        if not first:
            o, s = reset_all(env)
        first = False
        ep_ret = 0.0
        # [PC:t_loop] 25 steps
        while True:
            # [PC:select] epsilon-greedy per agent
            eps = max(cfg["eps_end"], 1.0 - step / cfg["eps_decay"] * (1.0 - cfg["eps_end"]))
            with torch.no_grad():
                greedy = q_all(qs, T(o).unsqueeze(0))[0].argmax(-1).cpu().numpy()
            a = np.where(rng.random(n) < eps, rng.integers(0, A, n), greedy)
            # [PC:execute] joint step
            o2, r, terminated, truncated, s2 = step_all(env, [int(x) for x in a])
            # [PC:store] store
            for k, v in zip(("o", "a", "r", "o2", "s", "s2", "d"), (o, a, r, o2, s, s2, float(terminated))):
                buf[k][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r.sum())
            o, s = o2, s2
            if size >= cfg["warmup"]:
                # [PC:sample] minibatch
                idx = rng.integers(0, size, B)
                bo, ba, br, bo2 = T(buf["o"][idx]), T(buf["a"][idx], torch.long), T(buf["r"][idx]), T(buf["o2"][idx])
                bs, bs2, bd = T(buf["s"][idx]), T(buf["s2"][idx]), T(buf["d"][idx])
                q_sa = q_all(qs, bo).gather(-1, ba.unsqueeze(-1)).squeeze(-1)          # (B, n)
                with torch.no_grad():
                    q_next = q_all(q_targ, bo2).max(-1).values                       # (B, n)
                # [PC:target] TD target
#@if mode in ("iql", "madqn")
                    y = br + gamma * (1 - bd).unsqueeze(-1) * q_next
                # [PC:loss] loss
                loss = F.mse_loss(q_sa, y)
#@elif mode == "vdn"
                    y = br.mean(-1) + gamma * (1 - bd) * q_next.sum(-1)
                # [PC:loss] loss
                loss = F.mse_loss(q_sa.sum(-1), y)
#@else
                    y = br.mean(-1) + gamma * (1 - bd) * mixer_targ(q_next, bs2)
                # [PC:loss] loss
                loss = F.mse_loss(mixer(q_sa, bs), y)
#@endif
                # [PC:update] gradient step, target copy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_targ.load_state_dict(qs.state_dict())
#@if mode == "qmix"
                    mixer_targ.load_state_dict(mixer.state_dict())
#@endif
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, 25, False)
        if len(rec.returns) % 200 == 0:
            print(f"[ma] step={step} team_return={ep_ret:.2f} eps={eps:.3f} loss={loss.item():.4f}", flush=True)
    env.close()
    torch.save(qs.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== on-policy (MA-A2C, MAPPO, MA-TRPO, MAACKTR)
MA_ONP = MA_UTILS + '''
#@if mode == "acktr"


class KFAC:
    """ACKTR의 K-FAC: Linear 층마다 A = E[a aᵀ](입력, bias 포함), G = E[g gᵀ](출력 기울기)의 이동 평균."""

    def __init__(self, model, decay, damping):
        self.layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.decay, self.damping, self.stats, self.capture = decay, damping, {}, False
        self.a, self.g = {}, {}
        for m in self.layers:
            m.register_forward_hook(self._fwd)
            m.register_full_backward_hook(self._bwd)

    def _fwd(self, m, inp, out):
        if self.capture:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            self.a[m] = torch.cat([x, torch.ones_like(x[:, :1])], 1)

    def _bwd(self, m, gin, gout):
        if self.capture:
            self.g[m] = gout[0].detach().reshape(-1, gout[0].shape[-1])

    def update_stats(self):
        for m in self.layers:
            a, g = self.a[m], self.g[m] * self.g[m].shape[0]        # 평균 손실의 기울기 → 표본별 기울기
            A, G = a.t() @ a / a.shape[0], g.t() @ g / g.shape[0]
            if m not in self.stats:
                self.stats[m] = [A, G]
            else:
                self.stats[m][0].mul_(self.decay).add_((1 - self.decay) * A)
                self.stats[m][1].mul_(self.decay).add_((1 - self.decay) * G)

    def precondition(self):
        """기울기 → Δ = (G + λI)⁻¹ ∇W (A + λI)⁻¹. 반환: [(층, Δ, 원래 기울기)]."""
        out = []
        for m in self.layers:
            A, G = self.stats[m]
            gw = torch.cat([m.weight.grad, m.bias.grad.unsqueeze(1)], 1)
            Ai = torch.linalg.inv(A + self.damping * torch.eye(A.shape[0], device=A.device))
            Gi = torch.linalg.inv(G + self.damping * torch.eye(G.shape[0], device=G.device))
            out.append((m, Gi @ gw @ Ai, gw))
        return out
#@endif
#@if mode == "trpo"


def flat_grad(y, params, **kw):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(y, params, **kw)])


def set_flat(params, flat):
    i = 0
    for p in params:
        k = p.numel()
        p.data.copy_(flat[i:i + k].view_as(p))
        i += k
#@endif


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(rollout_len=250)
    seed_everything(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od, sd = o.shape[0], o.shape[1], s.shape[0]
    A = int(env.action_space(env.possible_agents[0]).n)
    eye = torch.eye(n, device=device)
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
    with_id = lambda O: torch.cat([O, eye.expand(*O.shape[:-2], n, n)], -1)

    # [PC:input] shared actor, centralized critic
    actor = mlp(od + n, A, cfg["hidden"]).to(device)
    critic = mlp(sd, 1, cfg["hidden"]).to(device)
    opt_c = optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    # [PC:params] parameters
    N, gamma, lam = cfg["rollout_len"], cfg["gamma"], cfg["gae_lambda"]
#@if mode in ("a2c", "ppo")
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
#@elif mode == "acktr"
    kfac = KFAC(actor, cfg["stat_decay"], cfg["damping"])
#@endif
    step, ep_ret, it = 0, 0.0, 0
    # [PC:loop] iterations
    while step < total_steps:
        # [PC:rollout] rollout of N joint steps
        Os, As, Ss, Rs, ends, terms, vlast = [], [], [], [], [], [], []
        for _ in range(N):
            with torch.no_grad():
                a = torch.distributions.Categorical(logits=actor(with_id(T(o)))).sample().cpu().numpy()
            o2, r, terminated, truncated, s2 = step_all(env, [int(x) for x in a])
            Os.append(o)
            As.append(a)
            Ss.append(s)
            Rs.append(float(r.mean()))
            terms.append(float(terminated))
            end = terminated or truncated
            ends.append(float(end))
            vlast.append(s2)                           # episode가 끝나면 마지막 상태로 bootstrap
            step += 1
            ep_ret += float(r.sum())
            o, s = o2, s2
            if end:
                rec.episode(step, ep_ret, 25, False)
                ep_ret = 0.0
                o, s = reset_all(env)
        O, Aa, S = T(np.asarray(Os)), T(np.asarray(As), torch.long), T(np.asarray(Ss))
        Rt, Dt, Et = T(Rs), T(terms), T(ends)
        # [PC:gae] GAE on the centralized value
        with torch.no_grad():
            v = critic(S).squeeze(-1)
            v_next_end = critic(T(np.asarray(vlast))).squeeze(-1)
            v_next = torch.cat([v[1:], v_next_end[-1:]])
            v_next = torch.where(Et > 0, v_next_end, v_next) * (1 - Dt)
            delta = Rt + gamma * v_next - v
            adv, last = torch.zeros_like(Rt), 0.0
            for t in reversed(range(N)):
                last = delta[t] + gamma * lam * (1 - Et[t]) * last
                adv[t] = last
            v_targ = adv + v
            adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8)).unsqueeze(-1).expand(N, n)   # 모든 에이전트에 같은 이점
            logits_old = actor(with_id(O))
            logp_old = torch.distributions.Categorical(logits=logits_old).log_prob(Aa)
        # [PC:actor] actor update
#@if mode == "a2c"
        d = torch.distributions.Categorical(logits=actor(with_id(O)))
        a_loss = -(d.log_prob(Aa) * adv_n).mean() - cfg["entropy_coef"] * d.entropy().mean()
        opt_a.zero_grad()
        a_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        opt_a.step()
#@elif mode == "ppo"
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(N, device=device).chunk(cfg["minibatches"]):
                d = torch.distributions.Categorical(logits=actor(with_id(O[idx])))
                ratio = torch.exp(d.log_prob(Aa[idx]) - logp_old[idx])
                surr = torch.min(ratio * adv_n[idx], torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv_n[idx])
                a_loss = -surr.mean() - cfg["entropy_coef"] * d.entropy().mean()
                opt_a.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()
#@elif mode == "trpo"
        params = list(actor.parameters())
        d_old = torch.distributions.Categorical(logits=logits_old)

        def surrogate():
            d = torch.distributions.Categorical(logits=actor(with_id(O)))
            return (torch.exp(d.log_prob(Aa) - logp_old) * adv_n).mean()

        def kl():
            return torch.distributions.kl_divergence(d_old, torch.distributions.Categorical(logits=actor(with_id(O)))).mean()

        g = flat_grad(surrogate(), params)

        def Fv(x):
            gkl = flat_grad(kl(), params, create_graph=True)
            return flat_grad((gkl * x).sum(), params) + cfg["damping"] * x

        x, r_, p_ = torch.zeros_like(g), g.clone(), g.clone()
        rr = r_ @ r_
        for _ in range(cfg["cg_iters"]):
            Fp = Fv(p_)
            alpha = rr / (p_ @ Fp + 1e-10)
            x, r_ = x + alpha * p_, r_ - alpha * Fp
            rr_new = r_ @ r_
            p_, rr = r_ + rr_new / rr * p_, rr_new
        full = torch.sqrt(2 * cfg["max_kl"] / (x @ Fv(x) + 1e-10)) * x
        old = torch.cat([p.data.reshape(-1) for p in params])
        with torch.no_grad():
            base = surrogate()
            for frac in 0.5 ** np.arange(cfg["ls_steps"]):
                set_flat(params, old + frac * full)
                if kl() <= cfg["max_kl"] and surrogate() > base:
                    break
            else:
                set_flat(params, old)
        a_loss = -surrogate().detach()
#@else
        # Fisher 통계: 정책에서 표본 행동을 뽑아 그 log-likelihood의 기울기로 A, G를 쌓는다
        kfac.capture = True
        logits = actor(with_id(O)).reshape(-1, A)
        sampled = torch.distributions.Categorical(logits=logits.detach()).sample()
        actor.zero_grad()
        (-torch.distributions.Categorical(logits=logits).log_prob(sampled).mean()).backward()
        kfac.update_stats()
        kfac.capture = False
        d = torch.distributions.Categorical(logits=actor(with_id(O)))
        a_loss = -(d.log_prob(Aa) * adv_n).mean() - cfg["entropy_coef"] * d.entropy().mean()
        actor.zero_grad()
        a_loss.backward()
        pre = kfac.precondition()
        vfv = sum(float((dl * gw).sum()) for _, dl, gw in pre)                          # ≈ Δᵀ F̂ Δ
        nu = min(1.0, float(np.sqrt(2 * cfg["kl_clip"] / (cfg["lr_actor"] ** 2 * max(vfv, 1e-12)))))
        with torch.no_grad():
            for m, dl, _ in pre:
                m.weight.sub_(nu * cfg["lr_actor"] * dl[:, :-1])
                m.bias.sub_(nu * cfg["lr_actor"] * dl[:, -1])
#@endif
        # [PC:critic] centralized critic
        for _ in range(cfg["critic_epochs"]):
            for idx in torch.randperm(N, device=device).chunk(max(1, N // cfg["critic_batch"])):
                c_loss = F.mse_loss(critic(S[idx]).squeeze(-1), v_targ[idx])
                opt_c.zero_grad()
                c_loss.backward()
                opt_c.step()
        it += 1
        if it % 20 == 0:
            print(f"[ma] step={step} last_team_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"actor={float(a_loss.detach()):.4f} critic={c_loss.item():.4f}", flush=True)
    env.close()
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== off-policy 연속 (MADDPG, MATD3, MASAC)
MA_OFFC = MA_UTILS + '''


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=300, train_every=8)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    o, s = reset_all(env, seed)
    n, od = o.shape
    ad = int(env.action_space(env.possible_agents[0]).shape[0])
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC:input] per-agent actors, centralized critics
    H = cfg["hidden"]
    cin = n * od + n * ad
#@if mode == "masac"
    actors = nn.ModuleList([mlp(od, 2 * ad, H) for _ in range(n)]).to(device)
    critics = nn.ModuleList([nn.ModuleList([mlp(cin, 1, H), mlp(cin, 1, H)]) for _ in range(n)]).to(device)
    log_alpha = torch.zeros(n, device=device, requires_grad=True)
    opt_alpha = optim.Adam([log_alpha], lr=cfg["lr_alpha"])
    target_ent = -float(ad)

    def pi(i, O, deterministic=False):
        """squashed Gaussian → [0, 1]: a = (tanh(u) + 1) / 2. 반환 (행동, log π)."""
        mu, ls = actors[i](O).chunk(2, -1)
        std = ls.clamp(-5, 2).exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        t = torch.tanh(u)
        logp = (torch.distributions.Normal(mu, std).log_prob(u) - torch.log(0.5 * (1 - t.pow(2)) + 1e-6)).sum(-1)
        return (t + 1) / 2, logp
#@else
    actors = nn.ModuleList([mlp(od, ad, H, nn.Sigmoid()) for _ in range(n)]).to(device)
#@if mode == "matd3"
    critics = nn.ModuleList([nn.ModuleList([mlp(cin, 1, H), mlp(cin, 1, H)]) for _ in range(n)]).to(device)
#@else
    critics = nn.ModuleList([nn.ModuleList([mlp(cin, 1, H)]) for _ in range(n)]).to(device)
#@endif
#@endif
    actors_t, critics_t = copy.deepcopy(actors), copy.deepcopy(critics)
    opt_a = [optim.Adam(actors[i].parameters(), lr=cfg["lr_actor"]) for i in range(n)]
    opt_c = [optim.Adam(critics[i].parameters(), lr=cfg["lr_critic"]) for i in range(n)]
    # [PC:params] parameters
    cap, B, gamma, tau = cfg["buffer_size"], cfg["batch_size"], cfg["gamma"], cfg["tau"]
    buf = {"o": np.zeros((cap, n, od), np.float32), "a": np.zeros((cap, n, ad), np.float32),
           "r": np.zeros((cap, n), np.float32), "o2": np.zeros((cap, n, od), np.float32), "d": np.zeros(cap, np.float32)}
    ptr = size = step = 0
    c_loss = a_loss = torch.zeros(())
    Q = lambda net, O, Aj: net(torch.cat([O.reshape(O.shape[0], -1), Aj.reshape(Aj.shape[0], -1)], -1)).squeeze(-1)

    def soft(t, m):
        with torch.no_grad():
            for pt, p in zip(t.parameters(), m.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    first = True
    # [PC:ep_loop] episodes
    while step < total_steps:
        # [PC:reset] reset
        if not first:
            o, s = reset_all(env)
        first = False
        ep_ret = 0.0
        # [PC:t_loop] 25 steps
        while True:
            # [PC:select] actions
            if step < cfg["warmup"]:
                a = rng.random((n, ad)).astype(np.float32)
            else:
                with torch.no_grad():
                    Ot = T(o)
#@if mode == "masac"
                    a = torch.stack([pi(i, Ot[i:i + 1])[0][0] for i in range(n)]).cpu().numpy()
#@else
                    a = torch.stack([actors[i](Ot[i]) for i in range(n)]).cpu().numpy()
                a = np.clip(a + cfg["expl_noise"] * rng.standard_normal(a.shape), 0.0, 1.0).astype(np.float32)
#@endif
            # [PC:execute] joint step, store
            o2, r, terminated, truncated, _ = step_all(env, list(a))
            for k, v in zip(("o", "a", "r", "o2", "d"), (o, a, r, o2, float(terminated))):
                buf[k][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r.sum())
            o = o2
            if size >= cfg["warmup"] and step % cfg["train_every"] == 0:
                # [PC:sample] per agent
                for i in range(n):
                    idx = rng.integers(0, size, B)
                    bo, ba, br, bo2, bd = T(buf["o"][idx]), T(buf["a"][idx]), T(buf["r"][idx, i]), T(buf["o2"][idx]), T(buf["d"][idx])
                    # [PC:target] target
                    with torch.no_grad():
#@if mode == "maddpg"
                        a2 = torch.stack([actors_t[j](bo2[:, j]) for j in range(n)], 1)
                        y = br + gamma * (1 - bd) * Q(critics_t[i][0], bo2, a2)
#@elif mode == "matd3"
                        a2 = torch.stack([actors_t[j](bo2[:, j]) for j in range(n)], 1)
                        noise = (torch.randn_like(a2) * cfg["policy_noise"]).clamp(-cfg["noise_clip"], cfg["noise_clip"])
                        a2 = (a2 + noise).clamp(0.0, 1.0)
                        y = br + gamma * (1 - bd) * torch.min(Q(critics_t[i][0], bo2, a2), Q(critics_t[i][1], bo2, a2))
#@else
                        acts = [pi(j, bo2[:, j]) for j in range(n)]
                        a2 = torch.stack([x[0] for x in acts], 1)
                        q2 = torch.min(Q(critics_t[i][0], bo2, a2), Q(critics_t[i][1], bo2, a2))
                        y = br + gamma * (1 - bd) * (q2 - log_alpha[i].exp() * acts[i][1])
#@endif
                    # [PC:critic] critic
                    c_loss = sum(F.mse_loss(Q(c, bo, ba), y) for c in critics[i])
                    opt_c[i].zero_grad()
                    c_loss.backward()
                    opt_c[i].step()
                    # [PC:actor] actor
#@if mode == "matd3"
                    if step % (cfg["train_every"] * cfg["policy_delay"]) == 0:
                        ai = ba.clone()
                        ai[:, i] = actors[i](bo[:, i])
                        a_loss = -Q(critics[i][0], bo, ai).mean()
                        opt_a[i].zero_grad()
                        a_loss.backward()
                        opt_a[i].step()
                        # [PC:soft] soft update
                        soft(actors_t[i], actors[i])
                        soft(critics_t[i], critics[i])
#@elif mode == "maddpg"
                    ai = ba.clone()
                    ai[:, i] = actors[i](bo[:, i])
                    a_loss = -Q(critics[i][0], bo, ai).mean()
                    opt_a[i].zero_grad()
                    a_loss.backward()
                    opt_a[i].step()
                    # [PC:soft] soft update
                    soft(actors_t[i], actors[i])
                    soft(critics_t[i], critics[i])
#@else
                    ai = ba.clone()
                    act_i, logp_i = pi(i, bo[:, i])
                    ai[:, i] = act_i
                    a_loss = (log_alpha[i].exp().detach() * logp_i - torch.min(Q(critics[i][0], bo, ai), Q(critics[i][1], bo, ai))).mean()
                    opt_a[i].zero_grad()
                    a_loss.backward()
                    opt_a[i].step()
                    al_loss = -(log_alpha[i] * (logp_i.detach() + target_ent)).mean()
                    opt_alpha.zero_grad()
                    al_loss.backward()
                    opt_alpha.step()
                    # [PC:soft] soft update
                    soft(critics_t[i], critics[i])
#@endif
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, 25, False)
        if len(rec.returns) % 200 == 0:
            print(f"[ma] step={step} team_return={ep_ret:.2f} critic={float(c_loss.detach()):.4f} actor={float(a_loss.detach()):.4f}", flush=True)
    env.close()
    torch.save({"actors": actors.state_dict(), "critics": critics.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''
