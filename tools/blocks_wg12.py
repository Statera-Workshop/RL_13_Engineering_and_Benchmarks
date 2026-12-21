# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-12 (메타·계층·curriculum) + 보류 모델(GCIL, POMCP) 블록.
# 과제 분포: FrozenLake 무작위 지도 (generate_random_map, 4×4, p = 0.8, 미끄럼 없음; 시작 (0, 0), 목표 (3, 3), 구멍 위치가 과제마다 다름).

FL_TASKS = '''

# ======================================================================
# 과제 분포 (의사코드 밖): FrozenLake 무작위 지도
# ======================================================================
def make_task(rng, size=4):
    from gymnasium.envs.toy_text.frozen_lake import generate_random_map
    desc = generate_random_map(size=size, p=0.8, seed=int(rng.integers(1 << 30)))
    return gym.make("FrozenLake-v1", desc=desc, is_slippery=False), desc
'''

# ====================================================================== RL², SNAIL, Harlow (순차 메타 학습기 + PPO)
META_SEQ = '''
#@if game == "flr"
''' + FL_TASKS + '''
#@endif


# ======================================================================
# 시도(trial): 같은 과제에서 episode 여러 개를 이어서 (기억은 trial 안에서만 유지)
# ======================================================================
#@if game == "flr"
class Trial:
    """한 지도에서 E episode. 입력 x_t = [one-hot(관측), one-hot(직전 행동), 직전 보상, episode 시작 표시]."""
    n_obs, n_act = 16, 4

    def __init__(self, rng, episodes):
        self.env, _ = make_task(rng)
        self.left, self.done = episodes, False
        self.s, _ = self.env.reset(seed=int(rng.integers(1 << 30)))
        self.prev_a, self.prev_r, self.new_ep = None, 0.0, 1.0
        self.ep_ret, self.ep_len = 0.0, 0

    def obs(self):
        x = np.zeros(self.n_obs + self.n_act + 2, np.float32)
        x[int(self.s)] = 1.0
        if self.prev_a is not None:
            x[self.n_obs + self.prev_a] = 1.0
        x[-2], x[-1] = self.prev_r, self.new_ep
        return x

    def step(self, a):
        s2, r, terminated, truncated, _ = self.env.step(int(a))
        self.ep_ret += float(r)
        self.ep_len += 1
        self.prev_a, self.prev_r, self.new_ep = int(a), float(r), 0.0
        ended = None
        if terminated or truncated:
            ended = (self.ep_ret, self.ep_len, bool(terminated and r > 0))
            self.left -= 1
            self.ep_ret, self.ep_len = 0.0, 0
            if self.left == 0:
                self.done = True
            else:
                s2, _ = self.env.reset()
                self.new_ep = 1.0
        self.s = s2
        return float(r), ended
#@else
class Trial:
    """Harlow 과제 (Wang et al. 2018 단순판): 물체 묶음에서 새 물체 2개를 뽑고, 그중 하나가 이 episode 내내 보상 물체.
    매 시행 두 물체가 좌우 무작위 위치에 나온다. 관측 = [왼쪽 특징, 오른쪽 특징, 직전 행동, 직전 보상]. 행동 0 = 왼쪽, 1 = 오른쪽."""
    n_act = 2

    def __init__(self, rng, episodes, pool):
        self.rng, self.pool = rng, pool
        i, j = rng.choice(len(pool), 2, replace=False)
        self.objs, self.good = (pool[i], pool[j]), int(rng.integers(2))
        self.left, self.done, self.t = CFG["harlow_trials"], False, 0
        self.prev_a, self.prev_r = None, 0.0
        self._place()
        self.ep_ret = 0.0

    def _place(self):
        self.swap = int(self.rng.integers(2))

    def obs(self):
        a, b = self.objs if not self.swap else self.objs[::-1]
        x = np.concatenate([a, b, np.zeros(4, np.float32)])
        if self.prev_a is not None:
            x[len(a) * 2 + self.prev_a] = 1.0
        x[-2], x[-1] = self.prev_r, float(self.t == 0)
        return x

    def step(self, a):
        chosen = (int(a) ^ self.swap)                     # 고른 물체 번호
        r = 1.0 if chosen == self.good else 0.0
        self.ep_ret += r
        self.prev_a, self.prev_r, self.t = int(a), r, self.t + 1
        self.left -= 1
        ended = None
        if self.left == 0:
            self.done = True
            ended = (self.ep_ret, self.t, False)
        else:
            self._place()
        return r, ended
#@endif


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
#@if mode in ("rl2", "harlow")
class SeqPolicy(nn.Module):
    """RL²: GRU 기억 → 정책·가치 머리."""

    def __init__(self, d_in, n_act, hidden):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.pi, self.v = nn.Linear(hidden, n_act), nn.Linear(hidden, 1)

    def forward(self, x, h=None):
        """x (B, L, d) → logits (B, L, A), 값 (B, L), 은닉."""
        y, h = self.gru(self.inp(x), h)
        return self.pi(y), self.v(y).squeeze(-1), h
#@else
class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.pad = dilation
        self.conv = nn.Conv1d(c_in, 2 * c_out, 2, dilation=dilation)

    def forward(self, x):                                  # x (B, C, L)
        y = self.conv(F.pad(x, (self.pad, 0)))
        a, b = y.chunk(2, 1)
        return torch.cat([x, torch.tanh(a) * torch.sigmoid(b)], 1)   # dense block (입력과 이어 붙임)


class Attention(nn.Module):
    def __init__(self, c_in, key, value):
        super().__init__()
        self.q, self.k, self.v, self.key = nn.Linear(c_in, key), nn.Linear(c_in, key), nn.Linear(c_in, value), key

    def forward(self, x):                                  # x (B, L, C)
        L = x.shape[1]
        logits = self.q(x) @ self.k(x).transpose(1, 2) / np.sqrt(self.key)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        att = torch.softmax(logits.masked_fill(mask, -1e9), -1)
        return torch.cat([x, att @ self.v(x)], -1)


class SeqPolicy(nn.Module):
    """SNAIL: [TC 블록 (팽창 인과 합성곱)] + 인과 attention ×2 → 정책·가치 머리."""

    def __init__(self, d_in, n_act, hidden, max_len=512):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.att1 = Attention(hidden, 32, 32)
        c = hidden + 32
        self.tcs = nn.ModuleList()
        for i in range(int(np.ceil(np.log2(max_len)))):
            self.tcs.append(CausalConv(c, 16, 2 ** i))
            c += 16
        self.att2 = Attention(c, 32, 32)
        c += 32
        self.pi, self.v = nn.Linear(c, n_act), nn.Linear(c, 1)

    def forward(self, x, h=None):
        y = self.att1(F.relu(self.inp(x)))
        y = y.transpose(1, 2)
        for tc in self.tcs:
            y = tc(y)
        y = self.att2(y.transpose(1, 2))
        return self.pi(y), self.v(y).squeeze(-1), None
#@endif


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(batch_trials=4, epochs=2, episodes_per_trial=1)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
#@if game == "flr"
    d_in, n_act = Trial.n_obs + Trial.n_act + 2, Trial.n_act
    new_trial = lambda: Trial(rng, cfg["episodes_per_trial"])
#@else
    pool = rng.standard_normal((cfg["harlow_objects"], cfg["harlow_dim"])).astype(np.float32)
    d_in, n_act = 2 * cfg["harlow_dim"] + 4, 2
    new_trial = lambda: Trial(rng, 1, pool)
#@endif

    # [PC:input] sequence policy
    net = SeqPolicy(d_in, n_act, cfg["hidden"]).to(device)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
    # [PC:params] parameters
    gamma, lam, clip = cfg["gamma"], cfg["gae_lambda"], cfg["clip"]
    step, it = 0, 0
    # [PC:loop] iterations
    while step < total_steps:
        # [PC:sample_tasks] a batch of new tasks
        trials = [new_trial() for _ in range(cfg["batch_trials"])]
        B = len(trials)
        X, A, LP, V, R, M = [], [], [], [], [], []
        h, hist = None, []
        # [PC:rollout] run each trial with memory kept across its episodes
        with torch.no_grad():
            while not all(t.done for t in trials):
                x = np.stack([t.obs() for t in trials])
                hist.append(x)
#@if mode == "snail"
                logits, v, _ = net(torch.as_tensor(np.stack(hist, 1), device=device))
                logits, v = logits[:, -1], v[:, -1]
#@else
                logits, v, h = net(torch.as_tensor(x, device=device).unsqueeze(1), h)
                logits, v = logits[:, 0], v[:, 0]
#@endif
                d = torch.distributions.Categorical(logits=logits)
                a = d.sample()
                live = np.array([not t.done for t in trials], np.float32)
                r = np.zeros(B, np.float32)
                for i, t in enumerate(trials):
                    if t.done:
                        continue
                    r[i], ended = t.step(int(a[i]))
                    step += 1
                    if ended:
                        rec.episode(step, ended[0], ended[1], ended[2])
                X.append(x)
                A.append(a.cpu().numpy())
                LP.append(d.log_prob(a).cpu().numpy())
                V.append(v.cpu().numpy())
                R.append(r)
                M.append(live)
        X, A, LP, V, R, M = (torch.as_tensor(np.stack(z, 1), device=device) for z in (X, A, LP, V, R, M))
        L = X.shape[1]
        # [PC:gae] advantages over the whole trial (no cut at episode ends inside a trial)
        adv, last = torch.zeros_like(R), torch.zeros(B, device=device)
        for t in reversed(range(L)):
            nv = V[:, t + 1] * M[:, t + 1] if t + 1 < L else torch.zeros(B, device=device)
            delta = (R[:, t] + gamma * nv - V[:, t]) * M[:, t]
            last = delta + gamma * lam * last * (M[:, t + 1] if t + 1 < L else 0.0)
            adv[:, t] = last
        ret = adv + V
        valid = M > 0
        adv_n = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8)
        # [PC:ppo] PPO epochs over whole trials
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(B, device=device).chunk(max(1, B // cfg["trials_per_minibatch"])):
                logits, v, _ = net(X[idx])
                d = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(d.log_prob(A[idx].long()) - LP[idx])
                m = M[idx]
                surr = torch.min(ratio * adv_n[idx], ratio.clamp(1 - clip, 1 + clip) * adv_n[idx])
                loss = (-(surr * m).sum() + 0.5 * (((v - ret[idx]) ** 2) * m).sum() - cfg["entropy_coef"] * (d.entropy() * m).sum()) / m.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[meta] step={step} it={it} ma100={np.mean(rec.returns[-100:]):.3f} loss={float(loss.detach()):.4f}", flush=True)
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== MAML (정책 경사, FrozenLake 무작위 지도)
MAML = FL_TASKS + '''


def policy_logits(params, x):
    """함수형 MLP (적응된 파라미터로도 같은 함수를 쓴다)."""
    h = torch.tanh(x @ params[0] + params[1])
    h = torch.tanh(h @ params[2] + params[3])
    return h @ params[4] + params[5]


def run_episodes(env, params, n, rng, device, gamma):
    """n episode → (one-hot 관측, 행동, 할인 이후 반환(정규화 전), episode 반환 목록, step 수)."""
    S, A, G, rets, steps = [], [], [], [], 0
    for _ in range(n):
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        rs, ss, aa = [], [], []
        while True:
            x = F.one_hot(torch.as_tensor([int(s)], device=device), 16).float()
            with torch.no_grad():
                a = int(torch.distributions.Categorical(logits=policy_logits(params, x)).sample())
            s2, r, terminated, truncated, _ = env.step(a)
            ss.append(int(s))
            aa.append(a)
            rs.append(float(r))
            steps += 1
            s = s2
            if terminated or truncated:
                break
        g, out = 0.0, []
        for r in reversed(rs):
            g = r + gamma * g
            out.insert(0, g)
        S += ss
        A += aa
        G += out
        rets.append((sum(rs), len(rs), bool(terminated and rs[-1] > 0)))
    S = F.one_hot(torch.as_tensor(S, device=device), 16).float()
    return S, torch.as_tensor(A, device=device), torch.as_tensor(G, dtype=torch.float32, device=device), rets, steps


def pg_loss(params, S, A, G):
    adv = G - G.mean()                                   # 평균 기준선
    return -(torch.distributions.Categorical(logits=policy_logits(params, S)).log_prob(A) * adv).mean()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(meta_batch=2, episodes=4)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    H = cfg["hidden"]

    # [PC:input] initial policy parameters
    params = [nn.Parameter(torch.randn(16, H, device=device) * 0.3), nn.Parameter(torch.zeros(H, device=device)),
              nn.Parameter(torch.randn(H, H, device=device) * (1 / np.sqrt(H))), nn.Parameter(torch.zeros(H, device=device)),
              nn.Parameter(torch.randn(H, 4, device=device) * 0.01), nn.Parameter(torch.zeros(4, device=device))]
    opt = optim.Adam(params, lr=cfg["meta_lr"])
    # [PC:params] parameters
    alpha, gamma = cfg["inner_lr"], cfg["gamma"]
    step, it = 0, 0
    # [PC:loop] meta-iterations
    while step < total_steps:
        outer = 0.0
        # [PC:tasks] task batch
        for _ in range(cfg["meta_batch"]):
            env, _ = make_task(rng)
            # [PC:inner_data] K episodes with θ
            S, A, G, _, n = run_episodes(env, params, cfg["episodes"], rng, device, gamma)
            step += n
            # [PC:inner] adapted parameters
            grads = torch.autograd.grad(pg_loss(params, S, A, G), params, create_graph=not cfg["first_order"])
            adapted = [p - alpha * g for p, g in zip(params, grads)]
            # [PC:outer_data] K episodes with the adapted parameters
            S2, A2, G2, rets, n = run_episodes(env, [p.detach() for p in adapted], cfg["episodes"], rng, device, gamma)
            step += n
            for ret, length, succ in rets:
                rec.episode(step, ret, length, succ)
            outer = outer + pg_loss(adapted, S2, A2, G2)
            env.close()
        # [PC:meta_update] meta-update of θ
        opt.zero_grad()
        (outer / cfg["meta_batch"]).backward()
        opt.step()
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[maml] step={step} it={it} post-adaptation ma100={np.mean(rec.returns[-100:]):.3f}", flush=True)
    torch.save([p.detach().cpu() for p in params], os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== Meta-Gradient A2C (γ를 메타 학습)
METAGRAD = '''


def mlp_init(sizes, device):
    ps = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        ps += [nn.Parameter(torch.randn(i, o, device=device) / np.sqrt(i)), nn.Parameter(torch.zeros(o, device=device))]
    return ps


def mlp_f(ps, x):
    for k in range(0, len(ps) - 2, 2):
        x = torch.tanh(x @ ps[k] + ps[k + 1])
    return x @ ps[-2] + ps[-1]


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    enc = ObsEncoder(env.observation_space).to(device)
    n_act, H = int(env.action_space.n), cfg["hidden"]

    # [PC:input] actor-critic parameters θ and the meta-parameter η (γ = sigmoid(η))
    pi = mlp_init([enc.out_dim, H, n_act], device)
    vf = mlp_init([enc.out_dim, H, 1], device)
    theta = pi + vf
    eta = torch.tensor(float(np.log(cfg["gamma_init"] / (1 - cfg["gamma_init"]))), device=device, requires_grad=True)
    opt_eta = optim.Adam([eta], lr=cfg["meta_lr"])
    # [PC:params] parameters
    n, alpha, gbar = cfg["rollout_len"], cfg["lr"], cfg["gamma_outer"]
    s, _ = env.reset(seed=seed)
    step, ep_ret, ep_len, it = 0, 0.0, 0, 0

    def rollout(params):
        nonlocal s, step, ep_ret, ep_len
        S, A, R, S2, TE, EN = [], [], [], [], [], []
        for _ in range(n):
            with torch.no_grad():
                a = int(torch.distributions.Categorical(logits=mlp_f(params[:4], enc(torch.as_tensor(np.asarray([s]), dtype=torch.float32, device=device)))).sample())
            s2, r, terminated, truncated, _ = env.step(a)
            for z, v in zip((S, A, R, S2, TE, EN), (s, a, float(r), s2, float(terminated), float(terminated or truncated))):
                z.append(v)
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if terminated or truncated:
                rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
                ep_ret, ep_len = 0.0, 0
                s, _ = env.reset()
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return enc(T(S)), torch.as_tensor(A, device=device), T(R), enc(T(S2)), T(TE), T(EN)

    def a2c_loss(params, batch, gamma, value_term=True):
        X, A, R, X2, TE, EN = batch
        v = mlp_f(params[4:], X).squeeze(-1)
        with torch.no_grad():
            v2 = mlp_f(params[4:], X2).squeeze(-1)
        G, nxt = [], None
        for t in reversed(range(len(R))):                 # n-step 반환 (γ에 미분 가능)
            boot = v2[t] * (1 - TE[t])
            nxt = R[t] + gamma * (boot if (EN[t] > 0 or nxt is None) else nxt)
            G.insert(0, nxt)
        G = torch.stack(G)
        d = torch.distributions.Categorical(logits=mlp_f(params[:4], X))
        adv = G - v.detach()
        loss = -(d.log_prob(A) * adv).mean() - cfg["entropy_coef"] * d.entropy().mean()
        if value_term:
            loss = loss + 0.5 * ((G - v) ** 2).mean()
        return loss

    batch = None
    # [PC:loop] iterations
    while step < total_steps:
        # [PC:rollout] rollout τ with θ
        batch = rollout(theta) if batch is None else batch
        # [PC:inner] differentiable inner update with γ = sigmoid(η)
        grads = torch.autograd.grad(a2c_loss(theta, batch, torch.sigmoid(eta)), theta, create_graph=True)
        theta_new = [p - alpha * g.clamp(-cfg["grad_clip"], cfg["grad_clip"]) for p, g in zip(theta, grads)]
        # [PC:validate] next rollout τ' with θ'
        batch = rollout([p.detach() for p in theta_new])
        # [PC:meta] meta-gradient of the outer loss (fixed γ̄) with respect to η
        outer = a2c_loss(theta_new, batch, gbar, value_term=False)
        opt_eta.zero_grad()
        outer.backward()
        opt_eta.step()
        theta = [nn.Parameter(p.detach()) for p in theta_new]
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[metagrad] step={step} gamma={float(torch.sigmoid(eta)):.4f} "
                  f"ma100={np.mean(rec.returns[-100:]) if rec.returns else 0:.3f}", flush=True)
    env.close()
    torch.save({"theta": [p.detach().cpu() for p in theta], "gamma": float(torch.sigmoid(eta))}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== Curriculum (DQN, 무작위 지도 4×4 → 6×6 → 8×8)
CURRIC = FL_TASKS + '''


def features(desc, s):
    """지도 크기와 무관한 특징: 정규화 좌표, 목표까지 방향, 주변 3×3의 구멍·벽."""
    n = len(desc)
    r, c = divmod(int(s), n)
    f = [r / (n - 1), c / (n - 1), (n - 1 - r) / (n - 1), (n - 1 - c) / (n - 1)]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = r + dr, c + dc
            f.append(1.0 if not (0 <= rr < n and 0 <= cc < n) else (1.0 if desc[rr][cc] == "H" else 0.0))
    return np.asarray(f, np.float32)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=200, eval_every=10)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC:input] Q-network on size-independent features, curriculum of map sizes
    q = nn.Sequential(nn.Linear(13, cfg["hidden"]), nn.ReLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.ReLU(),
                      nn.Linear(cfg["hidden"], 4)).to(device)
    q_t = copy.deepcopy(q)
    opt = optim.Adam(q.parameters(), lr=cfg["lr"])
    stages = cfg["stages"]
    # [PC:params] parameters
    D = deque(maxlen=cfg["buffer_size"])
    stage, succ_hist, step, episodes = 0, deque(maxlen=100), 0, 0

    def evaluate():
        """목표 과제(가장 큰 지도)에서 무작위 지도 n개를 탐욕 정책으로 → 반환 목록."""
        out = []
        for _ in range(cfg["eval_maps"]):
            env, desc = make_task(rng, stages[-1])
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = int(q(T(features(desc, s)).unsqueeze(0)).argmax())
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                if terminated or truncated:
                    break
            out.append((ret, length, ret > 0))
            env.close()
        return out

    # [PC:loop] episodes
    while step < total_steps:
        # [PC:task] task of the current stage
        env, desc = make_task(rng, stages[stage])
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        eps = max(cfg["eps_end"], 1.0 - step / cfg["eps_decay"])
        # [PC:dqn] DQN episode
        while True:
            x = features(desc, s)
            with torch.no_grad():
                a = int(rng.integers(4)) if rng.random() < eps else int(q(T(x).unsqueeze(0)).argmax())
            s2, r, terminated, truncated, _ = env.step(a)
            D.append((x, a, float(r), features(desc, s2), float(terminated)))
            step += 1
            s = s2
            if len(D) >= cfg["warmup"]:
                b = [D[i] for i in rng.integers(0, len(D), cfg["batch_size"])]
                X, A_, R_, X2, Dn = (T([z[k] for z in b]) for k in range(5))
                with torch.no_grad():
                    y = R_ + cfg["gamma"] * (1 - Dn) * q_t(X2).gather(1, q(X2).argmax(1, keepdim=True)).squeeze(1)
                loss = F.smooth_l1_loss(q(X).gather(1, A_.long().unsqueeze(1)).squeeze(1), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_t.load_state_dict(q.state_dict())
            if terminated or truncated:
                break
        env.close()
        succ_hist.append(float(terminated and r > 0))
        episodes += 1
        # [PC:advance] move to the next stage when the current one is mastered
        if stage < len(stages) - 1 and len(succ_hist) == 100 and np.mean(succ_hist) >= cfg["advance_at"]:
            stage += 1
            succ_hist.clear()
            print(f"[curriculum] step={step} -> stage {stage} (map {stages[stage]}x{stages[stage]})", flush=True)
        # [PC:eval] evaluation on the target task (these episodes are the recorded returns)
        if episodes % cfg["eval_every"] == 0:
            for ret, length, succ in evaluate():
                rec.episode(step, ret, length, succ)
    rec.close()
'''

# ====================================================================== Option-Critic (표 기반, FrozenLake 8×8)
OPTIONS = '''


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    rng = np.random.default_rng(seed)
    seed_everything(seed)
    env = make_env()
    rec = Recorder(out_dir, name, seed)
    nS, nA, K = env.observation_space.n, env.action_space.n, cfg["options"]

    # [PC:input] tables: Q_Ω(s, ω), Q_U(s, ω, a), intra-option policy θ, terminations ϑ
    Q = np.zeros((nS, K))
    QU = np.zeros((nS, K, nA))
    theta = np.zeros((nS, K, nA))
    vartheta = np.zeros((nS, K))
    beta = lambda s, w: 1 / (1 + np.exp(-vartheta[s, w]))
    # [PC:params] parameters
    g, a_c, a_th, a_b, xi, temp = cfg["gamma"], cfg["lr_critic"], cfg["lr_theta"], cfg["lr_beta"], cfg["xi"], cfg["temperature"]
    pick = lambda s: int(rng.integers(K)) if rng.random() < cfg["eps"] else int(np.argmax(Q[s] + 1e-6 * rng.random(K)))
    step, first = 0, True
    # [PC:loop] episodes
    while step < total_steps:
        s = env.reset(seed=seed)[0] if first else env.reset()[0]
        first = False
        # [PC:choose] choose an option ε-greedily on Q_Ω
        w = pick(s)
        ret, length = 0.0, 0
        while True:
            # [PC:act] act with the option's softmax policy
            p = softmax(theta[s, w] / temp)
            a = int(rng.choice(nA, p=p))
            s2, r, terminated, truncated, _ = env.step(a)
            step += 1
            ret += float(r)
            length += 1
            # [PC:critic] intra-option Q-learning
            U = 0.0 if terminated else (1 - beta(s2, w)) * Q[s2, w] + beta(s2, w) * Q[s2].max()
            QU[s, w, a] += a_c * (r + g * U - QU[s, w, a])
            Q[s, w] = (softmax(theta[s, w] / temp) * QU[s, w]).sum()
            # [PC:policy] intra-option policy gradient
            grad = -p
            grad[a] += 1
            theta[s, w] += a_th * (QU[s, w, a] - Q[s, w]) * grad / temp
            # [PC:termination] termination gradient
            if not terminated:
                b = beta(s2, w)
                vartheta[s2, w] -= a_b * b * (1 - b) * (Q[s2, w] - Q[s2].max() + xi)
            if terminated or truncated:
                break
            # [PC:switch] terminate and choose a new option
            if rng.random() < beta(s2, w):
                w = pick(s2)
            s = s2
        rec.episode(step, ret, length, is_success(terminated, r))
        if len(rec.returns) % 1000 == 0:
            print(f"[options] step={step} episodes={len(rec.returns)} ma100={np.mean(rec.returns[-100:]):.3f}", flush=True)
    env.close()
    np.savez(os.path.join(out_dir, "tables.npz"), Q=Q, QU=QU, theta=theta, vartheta=vartheta)
    rec.close()
'''

# ====================================================================== GCIL (목표 조건 모방 + hindsight, FrozenLake 4×4)
GCIL = '''


def expert_path(desc, start, goal):
    """BFS 최단 경로의 행동 목록 (구멍 피함). 시연용."""
    n = len(desc)
    moves = [(0, -1), (1, 0), (0, 1), (-1, 0)]                   # FrozenLake: 0 왼쪽, 1 아래, 2 오른쪽, 3 위
    prev, q = {start: None}, deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            break
        r, c = divmod(s, n)
        for a, (dr, dc) in enumerate(moves):
            rr, cc = min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1)
            s2 = rr * n + cc
            if s2 not in prev and desc[rr][cc] != "H":
                prev[s2] = (s, a)
                q.append(s2)
    if goal not in prev:
        return None
    acts, s = [], goal
    while prev[s] is not None:
        s, a = prev[s]
        acts.insert(0, a)
    return acts


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    desc = ["".join(ch.decode() if isinstance(ch, bytes) else ch for ch in row) for row in env.unwrapped.desc]
    nS = env.observation_space.n
    goals = [i for i in range(nS) if desc[i // len(desc)][i % len(desc)] in "FG" and i != 0]
    one = lambda idx: F.one_hot(torch.as_tensor(idx, device=device).long(), nS).float()

    # [PC:input] goal-conditioned policy π(a | s, g)
    pi = nn.Sequential(nn.Linear(2 * nS, cfg["hidden"]), nn.ReLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.ReLU(),
                       nn.Linear(cfg["hidden"], 4)).to(device)
    opt = optim.Adam(pi.parameters(), lr=cfg["lr"])
    # [PC:params] parameters
    D = deque(maxlen=cfg["buffer_size"])
    # [PC:demos] expert demonstrations for a few goals
    for g in rng.choice(goals, cfg["demo_goals"], replace=False):
        acts = expert_path(desc, 0, int(g))
        s = 0
        for a in acts or []:
            D.append((s, int(g), a))
            s = int(env.unwrapped.P[s][a][0][1])
    step, first = 0, True
    # [PC:loop] episodes toward random goals
    while step < total_steps:
        g = int(rng.choice(goals))
        s = env.reset(seed=seed)[0] if first else env.reset()[0]
        first = False
        traj, ret, length = [], 0.0, 0
        while True:
            # [PC:act] act toward g (ε exploration)
            with torch.no_grad():
                a = int(rng.integers(4)) if rng.random() < cfg["eps"] else int(pi(torch.cat([one([s]), one([g])], -1)).argmax())
            s2, _, terminated, truncated, _ = env.step(a)
            traj.append((int(s), a))
            step += 1
            length += 1
            reached = int(s2) == g
            s = s2
            if reached or terminated or truncated or length >= cfg["max_len"]:
                break
        # [PC:relabel] hindsight: later states become goals (last visit of each state only, no-move steps skipped)
        states = [t[0] for t in traj] + [int(s)]
        fell = desc[int(s) // len(desc)][int(s) % len(desc)] == "H"
        last = len(states) - (1 if fell else 0)
        for j in range(1, last):
            seen = {states[j]}
            for i in range(j - 1, -1, -1):
                if states[i] in seen:
                    continue
                seen.add(states[i])                                  # 뒤에서부터 처음 = j 전 마지막 방문 (루프 제거)
                if states[i + 1] != states[i]:
                    D.append((states[i], states[j], traj[i][1]))
        # [PC:bc] behavior cloning on demonstrations + relabeled data
        for _ in range(cfg["updates_per_episode"]):
            b = [D[i] for i in rng.integers(0, len(D), cfg["batch_size"])]
            S_, G_, A_ = (torch.as_tensor([z[k] for z in b], device=device) for k in range(3))
            loss = F.cross_entropy(pi(torch.cat([one(S_), one(G_)], -1)), A_.long())
            opt.zero_grad()
            loss.backward()
            opt.step()
        # [PC:eval] greedy evaluation episode toward a random goal (recorded return = 1 if reached)
        g, s_e, ok, n_e = int(rng.choice(goals)), env.reset()[0], False, 0
        while n_e < cfg["max_len"]:
            with torch.no_grad():
                s_e, _, te, tr, _ = env.step(int(pi(torch.cat([one([s_e]), one([g])], -1)).argmax()))
            n_e += 1
            if int(s_e) == g:
                ok = True
                break
            if te or tr:
                break
        rec.episode(step, float(ok), n_e, ok)
        if len(rec.returns) % 500 == 0:
            print(f"[gcil] step={step} success(ma100)={np.mean(rec.returns[-100:]):.3f} data={len(D)} loss={loss.item():.4f}", flush=True)
    env.close()
    torch.save(pi.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ====================================================================== POMCP (숨은 목표 격자, 직접 구현)
POMCP = '''


class HiddenGoalGrid:
    """5×5 격자, 가운데에서 시작. 목표는 오른쪽 위 또는 왼쪽 아래 모서리 중 하나(숨김).
    관측 = 목표 방향 신호(정확도 p_obs), 모서리 두 곳에 들어가면 끝: 맞으면 +10, 틀리면 −10, step마다 −0.1, 최대 30 step."""
    n, corners = 5, ((0, 4), (4, 0))
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, p_obs, rng):
        self.p_obs, self.rng = p_obs, rng

    def reset(self):
        self.pos, self.goal, self.t = (2, 2), int(self.rng.integers(2)), 0
        return self.observe(self.goal)

    def observe(self, goal, rng=None):
        rng = rng or self.rng
        return goal if rng.random() < self.p_obs else 1 - goal

    def sim_step(self, pos, goal, a, t, rng):
        """생성 모형 (계획에서도 같은 것을 쓴다). 반환: (pos', obs, r, done)."""
        dr, dc = self.moves[a]
        pos2 = (min(max(pos[0] + dr, 0), self.n - 1), min(max(pos[1] + dc, 0), self.n - 1))
        if pos2 in self.corners:
            return pos2, None, (10.0 if self.corners.index(pos2) == goal else -10.0), True
        return pos2, self.observe(goal, rng), -0.1, t + 1 >= 30

    def step(self, a):
        self.pos, o, r, done = self.sim_step(self.pos, self.goal, a, self.t, self.rng)
        self.t += 1
        return o, r, done


class HNode:
    __slots__ = ("N", "V", "children", "particles")

    def __init__(self):
        self.N, self.V, self.children, self.particles = 0, 0.0, {}, []


def pomcp_plan(env, root, pos, t, cfg, rng):
    """POMCP: 루트 belief(입자)에서 상태를 뽑아 UCB 트리 탐색, 새 노드는 무작위 rollout."""
    def rollout(pos, goal, t, depth):
        ret, disc = 0.0, 1.0
        for d in range(depth, cfg["max_depth"]):
            pos, o, r, done = env.sim_step(pos, goal, int(rng.integers(4)), t, rng)
            ret += disc * r
            disc *= cfg["gamma"]
            t += 1
            if done:
                break
        return ret

    def simulate(node, pos, goal, t, depth):
        if depth >= cfg["max_depth"]:
            return 0.0
        if not node.children:
            node.children = {a: HNode() for a in range(4)}
            return rollout(pos, goal, t, depth)
        logN = np.log(node.N + 1)
        a = max(range(4), key=lambda b: float("inf") if node.children[b].N == 0
                else node.children[b].V + cfg["ucb_c"] * np.sqrt(logN / node.children[b].N))
        pos2, o, r, done = env.sim_step(pos, goal, a, t, rng)
        ch = node.children[a]
        q = r
        if not done:
            obs_node = ch.children.setdefault(("o", o), HNode())
            obs_node.particles.append(goal)
            q += cfg["gamma"] * simulate(obs_node, pos2, goal, t + 1, depth + 1)
        ch.N += 1
        ch.V += (q - ch.V) / ch.N
        node.N += 1
        return q

    for _ in range(cfg["simulations"]):
        goal = int(rng.choice(root.particles))                  # belief에서 상태 표본
        simulate(root, pos, goal, t, 0)
    acts = {a: ch for a, ch in root.children.items() if isinstance(a, int)}
    return max(acts, key=lambda a: acts[a].V)


# ======================================================================
# train(): 의사코드 순서 (계획만, 학습 없음)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = HiddenGoalGrid(cfg["p_obs"], rng)
    rec = Recorder(out_dir, name, seed)
    t0 = time.time()
    rand_rets, step = [], 0
    # [PC:input] simulator, particle belief
    # [PC:params] parameters
    n_ep = max(1, total_steps // 30)
    # [PC:loop] episodes
    for ep in range(n_ep):
        o = env.reset()
        # [PC:belief] initial belief: particles from the prior, filtered by the first observation
        root = HNode()
        root.particles = [g for g in rng.integers(0, 2, cfg["particles"]) if rng.random() < (cfg["p_obs"] if g == o else 1 - cfg["p_obs"])]
        ret, length = 0.0, 0
        while True:
            # [PC:search] tree search from the belief
            a = pomcp_plan(env, root, env.pos, env.t, cfg, rng)
            # [PC:act] act, observe
            o, r, done = env.step(a)
            ret += r
            length += 1
            step += 1
            if done:
                break
            # [PC:update] belief update: keep the subtree, reinvigorate particles
            nxt = root.children[a].children.get(("o", o))
            root = nxt if nxt is not None and nxt.particles else HNode()
            while len(root.particles) < cfg["particles"]:            # 입자 보충 (관측 가능도로 거부 표본)
                g = int(rng.integers(2))
                if rng.random() < (cfg["p_obs"] if g == o else 1 - cfg["p_obs"]):
                    root.particles.append(g)
        rec.episode(step, ret, length, ret > 0)
    # 의사코드 밖: 기준값 (무작위 정책, 목표를 아는 최적 정책 = 2 step 이동 후 도착)
    for _ in range(200):
        env.reset()
        ret = 0.0
        while True:
            _, r, done = env.step(int(rng.integers(4)))
            ret += r
            if done:
                break
        rand_rets.append(ret)
    optimal = -0.1 * 3 + 10.0                                       # 가운데에서 모서리까지 4 step (마지막 step은 +10)
    rnd, final = float(np.mean(rand_rets)), float(np.mean(rec.returns[-100:]))
    extra = dict(random_return=round(rnd, 3), optimal_known_goal=optimal, normalized=round(100 * (final - rnd) / (optimal - rnd), 2))
    print(f"[pomcp] random={rnd:.2f} optimal(known goal)={optimal:.2f} normalized={extra['normalized']} ({time.time() - t0:.0f}s)", flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")                   # 학습 확인은 normalized >= 50으로 판정 (계획만 하므로)
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
'''

# ====================================================================== MountainCarContinuous 물리 변경 과제 (MAMBA, MACAW)
MCC_TASKS = '''

# ======================================================================
# 과제 분포 (의사코드 밖): MountainCarContinuous, 엔진 힘 power ~ U[power_min, power_max] (기본 0.0015)
# ======================================================================
def make_task(power):
    env = gym.make("MountainCarContinuous-v0")
    env.unwrapped.power = float(power)
    return env


def rule_action(s):
    """데이터·기준선용 규칙 정책: 속도 방향으로 최대 가속."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)
'''

MACAW = MCC_TASKS + '''


def collect(power, n_episodes, seed, sigma, gamma):
    """과제 하나의 고정 데이터셋: 무작위·규칙·잡음 규칙 episode 1/3씩. 반환: (s, a, G) 배열, 종류별 평균 반환."""
    env = make_task(power)
    env.action_space.seed(seed)
    rng = np.random.default_rng(seed)
    S, A, G, rets = [], [], [], {0: [], 1: [], 2: []}
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + k)
        ss, aa, rr = [], [], []
        while True:
            a = env.action_space.sample() if kind == 0 else rule_action(s)
            if kind == 2:
                a = np.clip(a + sigma * rng.standard_normal(1), -1, 1).astype(np.float32)
            s2, r, terminated, truncated, _ = env.step(a)
            ss.append(s)
            aa.append(a)
            rr.append(float(r))
            s = s2
            if terminated or truncated:
                break
        g, gs = 0.0, []
        for r in reversed(rr):                                # 몬테카를로 반환 (episode 끝까지)
            g = r + gamma * g
            gs.insert(0, g)
        S += ss
        A += aa
        G += gs
        rets[kind].append(sum(rr))
    env.close()
    return (np.asarray(S, np.float32), np.asarray(A, np.float32).reshape(-1, 1), np.asarray(G, np.float32),
            {k: float(np.mean(v)) for k, v in rets.items()})


def mlp_init(sizes, device):
    ps = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        ps += [nn.Parameter(torch.randn(i, o, device=device) * np.sqrt(2.0 / i)), nn.Parameter(torch.zeros(o, device=device))]
    return ps


def mlp_f(ps, x):
    for k in range(0, len(ps) - 2, 2):
        x = F.relu(x @ ps[k] + ps[k + 1])
    return x @ ps[-2] + ps[-1]


# ======================================================================
# train(): 의사코드 순서 (예산 --steps = 메타 경사 step 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(train_tasks=2, data_episodes=3, eval_every=500, test_support_episodes=3)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    H, gamma = cfg["hidden"], cfg["gamma"]

    # [PC:data] fixed offline datasets of the training tasks
    powers = rng.uniform(cfg["power_min"], cfg["power_max"], cfg["train_tasks"])
    data = []
    for i, p in enumerate(powers):
        S, A, G, _ = collect(p, cfg["data_episodes"], seed * 1000 + i, cfg["noise_sigma"], gamma)
        data.append((T(S), T(A), T(G)))
    g_scale = float(np.mean([d[2].abs().mean().item() for d in data])) + 1e-6       # 반환 척도 (가치 학습 안정화)
    print(f"[data] tasks={len(data)} transitions={sum(len(d[2]) for d in data)} powers={np.round(powers, 5).tolist()}", flush=True)
    # [PC:input] value V_φ, policy π_θ with an advantage head
    sn = torch.tensor([[1 / 1.2, 1 / 0.07]], device=device)                           # 관측 정규화 (위치, 속도 범위)
    phi = mlp_init([2, H, H, 1], device)
    theta = mlp_init([2, H, H, 2], device)                                            # 평균, log 표준편차
    adv_head = mlp_init([3, H, 1], device)
    opt = optim.Adam(phi + theta + adv_head, lr=cfg["meta_lr"])
    # [PC:params] parameters
    a_v, a_p, temp, wmax, lam_adv = cfg["inner_lr_v"], cfg["inner_lr_pi"], cfg["temperature"], cfg["w_max"], cfg["adv_weight"]

    def v_loss(ph, s, g):
        return ((mlp_f(ph, s * sn).squeeze(-1) - g / g_scale) ** 2).mean()

    def logp(th, s, a):
        out = mlp_f(th, s * sn)
        mean, log_std = torch.tanh(out[:, :1]), out[:, 1:].clamp(-4, 1)
        return torch.distributions.Normal(mean, log_std.exp()).log_prob(a).sum(-1)

    def awr_loss(th, ph, s, a, g):
        with torch.no_grad():
            adv = g / g_scale - mlp_f(ph, s * sn).squeeze(-1)
            w = torch.exp(adv / temp).clamp(max=wmax)
        return -(w * logp(th, s, a)).mean(), adv

    def adapt(s, a, g, steps, create_graph):
        """MACAW 내부 갱신: 가치 먼저, 그다음 정책 (AWR + advantage 회귀 머리)."""
        ph, th, ah = phi, theta, adv_head
        for _ in range(steps):
            gv = torch.autograd.grad(v_loss(ph, s, g), ph, create_graph=create_graph)
            ph = [p - a_v * q for p, q in zip(ph, gv)]
            lp, adv = awr_loss(th, ph, s, a, g)
            la = ((mlp_f(ah, torch.cat([s * sn, a], -1)).squeeze(-1) - adv) ** 2).mean()
            gp = torch.autograd.grad(lp + lam_adv * la, th + ah, create_graph=create_graph)
            th = [p - a_p * q for p, q in zip(th, gp[:len(th)])]
            ah = [p - a_p * q for p, q in zip(ah, gp[len(th):])]
        return ph, th

    def evaluate(step):
        """새 과제: 그 과제의 작은 오프라인 데이터로 적응한 뒤 환경에서 평가 (기록되는 반환)."""
        p = float(rng.uniform(cfg["power_min"], cfg["power_max"]))
        S, A, G, kind_ret = collect(p, cfg["test_support_episodes"], int(rng.integers(1 << 30)), cfg["noise_sigma"], gamma)
        ph, th = adapt(T(S), T(A), T(G), cfg["test_inner_steps"], False)
        env = make_task(p)
        for k in range(cfg["eval_episodes"]):
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = torch.tanh(mlp_f(th, T(s).unsqueeze(0) * sn)[0, :1]).cpu().numpy()
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                if terminated or truncated:
                    break
            rec.episode(step, ret, length, is_success(terminated, r))
        env.close()
        return kind_ret

    t0, base = time.time(), []
    # [PC:loop] meta-gradient steps
    for k in range(1, total_steps + 1):
        meta = 0.0
        # [PC:tasks] meta-batch of training tasks
        for i in rng.choice(len(data), cfg["meta_batch"], replace=len(data) < cfg["meta_batch"]):
            S, A, G = data[i]
            sup = torch.as_tensor(rng.integers(0, len(G), cfg["batch_size"]), device=device)
            qry = torch.as_tensor(rng.integers(0, len(G), cfg["batch_size"]), device=device)
            # [PC:inner] inner adaptation on the support batch
            ph, th = adapt(S[sup], A[sup], G[sup], 1, True)
            # [PC:outer] outer losses on the query batch with the adapted parameters
            meta = meta + v_loss(ph, S[qry], G[qry]) + awr_loss(th, ph, S[qry], A[qry], G[qry])[0]
        # [PC:meta_update] meta-update
        opt.zero_grad()
        (meta / cfg["meta_batch"]).backward()
        nn.utils.clip_grad_norm_(phi + theta + adv_head, 10.0)
        opt.step()
        # [PC:if_eval] adaptation test on a new task
        if k % cfg["eval_every"] == 0 or k == total_steps:
            base.append(evaluate(k))
            print(f"[macaw] step={k} meta_loss={float(meta.detach()) / cfg['meta_batch']:.4f} "
                  f"eval_ma={np.mean(rec.returns[-20:]):.2f} ({time.time() - t0:.0f}s)", flush=True)
    rnd, rule = float(np.mean([b[0] for b in base])), float(np.mean([b[1] for b in base]))
    final = float(np.mean(rec.returns[-20:]))
    extra = dict(random_return=round(rnd, 3), rule_return=round(rule, 3), offline_return=round(final, 3),
                 normalized=round(100 * (final - rnd) / (rule - rnd), 2) if rule != rnd else None)
    print(f"[offline] " + ", ".join(f"{a}={b}" for a, b in extra.items()), flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
'''

MAMBA = MCC_TASKS + '''


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


class Belief(nn.Module):
    """과제 belief: GRU가 (s, a, r, s') 전이를 읽어 b를 갱신 (VariBAD식 결정적 encoder)."""

    def __init__(self, b_dim, hidden):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(6, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, b_dim)

    def forward(self, b, tr):
        return self.gru(self.inp(tr), b)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=600, train_every=20, batch_size=8, seg_len=16, horizon=5)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    sn = torch.tensor([1 / 1.2, 1 / 0.07], device=device)
    Hd, Bd = cfg["hidden"], cfg["belief_dim"]

    # [PC:input] belief encoder, belief-conditioned world model, actor, critic
    enc = Belief(Bd, Hd).to(device)
    model = mlp(2 + 1 + Bd, 2 + 2, Hd).to(device)                     # → Δs (정규화), r̂, 종료 logit
    actor = mlp(2 + Bd, 2, Hd).to(device)                             # → 평균, log 표준편차
    critic = mlp(2 + Bd, 1, Hd).to(device)
    critic_t = copy.deepcopy(critic)
    opt_m = optim.Adam(list(enc.parameters()) + list(model.parameters()), lr=cfg["lr_model"])
    opt_a, opt_c = optim.Adam(actor.parameters(), lr=cfg["lr_actor"]), optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    # [PC:params] parameters
    Hz, gamma, lam = cfg["horizon"], cfg["gamma"], cfg["lambda_"]
    trials = deque(maxlen=cfg["buffer_trials"])                      # trial마다 (s, a, r, s2, term, b_before) 목록

    def step_model(s, a, b):
        out = model(torch.cat([s * sn, a, b], -1))
        return s + out[..., :2] / sn, out[..., 2], out[..., 3]

    def act(s, b, explore):
        out = actor(torch.cat([s * sn, b], -1))
        mean, std = out[..., :1], out[..., 1:].clamp(-4, 1).exp()
        u = mean + std * torch.randn_like(mean) if explore else mean
        return torch.tanh(u)

    def run_trial(step, explore=True):
        """과제 하나(새 power)에서 episode 여러 개, belief는 trial 안에서 유지."""
        p = float(rng.uniform(cfg["power_min"], cfg["power_max"]))
        env = make_task(p)
        b = torch.zeros(1, Bd, device=device)
        tr = []
        for e in range(cfg["episodes_per_trial"]):
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = act(T(s).unsqueeze(0), b, explore)[0].cpu().numpy() if step >= cfg["prefill"] else env.action_space.sample()
                s2, r, terminated, truncated, _ = env.step(a)
                tr.append((s, a, float(r), s2, float(terminated), b[0].cpu().numpy()))
                with torch.no_grad():
                    b = enc(b, T(np.concatenate([np.asarray(s) * sn.cpu().numpy(), a, [r / 100.0],
                                                 np.asarray(s2) * sn.cpu().numpy()])).unsqueeze(0))
                step += 1
                ret += float(r)
                length += 1
                s = s2
                if step % cfg["train_every"] == 0 and len(trials) > 0 and step > cfg["prefill"]:
                    train_once()
                if terminated or truncated:
                    break
            rec.episode(step, ret, length, is_success(terminated, r))
        env.close()
        trials.append(tr)
        return step

    def sample_segments():
        """trial에서 길이 L 구간들, 시작 belief는 저장값 (stored state)."""
        out = [[] for _ in range(6)]
        L = cfg["seg_len"]
        for _ in range(cfg["batch_size"]):
            tr = trials[int(rng.integers(len(trials)))]
            st = int(rng.integers(0, max(1, len(tr) - L)))
            seg = tr[st:st + L]
            while len(seg) < L:
                seg = seg + seg[-1:]
            for k in range(6):
                out[k].append([x[k] for x in seg])
        return [T(np.asarray(o, dtype=np.float32)) for o in out]

    def train_once():
        S, A, R, S2, TE, B0 = sample_segments()                      # (B, L, ...)
        A = A.reshape(*A.shape[:2], 1)
        # 의사코드 model: world model + belief on real segments
        b, bs = B0[:, 0], []
        for t in range(S.shape[1]):
            bs.append(b)
            b = enc(b, torch.cat([S[:, t] * sn, A[:, t], R[:, t:t + 1] / 100.0, S2[:, t] * sn], -1))
        Bs = torch.stack(bs, 1)
        out = model(torch.cat([S * sn, A, Bs], -1))
        loss_m = F.mse_loss(out[..., :2], (S2 - S) * sn) + F.mse_loss(out[..., 2], R / 100.0) + \\
            F.binary_cross_entropy_with_logits(out[..., 3], TE)
        opt_m.zero_grad()
        loss_m.backward()
        opt_m.step()
        # 의사코드 imagine: imagination from real states with their beliefs
        s, bb = S.reshape(-1, 2), Bs.detach().reshape(-1, Bd)
        lats, rews, conts = [torch.cat([s * sn, bb], -1)], [], []
        for _ in range(Hz):
            a = act(s, bb, True)
            s, r, d = step_model(s, a, bb)
            lats.append(torch.cat([s * sn, bb], -1))
            rews.append(r * 100.0)
            conts.append(1 - torch.sigmoid(d))
        X = torch.stack(lats, 1)
        Rw, Cn = torch.stack(rews, 1), torch.stack(conts, 1)
        with torch.no_grad():
            V = critic_t(X).squeeze(-1)
        # 의사코드 returns: lambda-returns
        G, last = torch.zeros_like(Rw), V[:, -1]
        for t in reversed(range(Hz)):
            last = Rw[:, t] + gamma * Cn[:, t] * ((1 - lam) * V[:, t + 1] + lam * last)
            G[:, t] = last
        # 의사코드 critic: critic
        loss_c = F.mse_loss(critic(X[:, :-1].detach()).squeeze(-1), G.detach())
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
        # 의사코드 actor: actor (backpropagation through the model)
        loss_a = -G.mean() / cfg["return_scale"]
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        with torch.no_grad():
            for pt, p in zip(critic_t.parameters(), critic.parameters()):
                pt.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)

    step = 0
    # [PC:loop] trials on new tasks
    while step < total_steps:
        # [PC:trial] one trial on a new task (belief kept across its episodes); every U steps (train_once):
        # [PC:model] world model and belief
        # [PC:imagine] imagination
        # [PC:returns] lambda-returns
        # [PC:critic] critic
        # [PC:actor] actor
        step = run_trial(step)
        if len(rec.returns) % 10 == 0:
            print(f"[mamba] step={step} trials={len(trials)} ma20={np.mean(rec.returns[-20:]):.2f}", flush=True)
    rec.close()
'''
