# -*- coding: utf-8 -*-
# WG-RL-13 rl36: 트랙 X 연속 RL (과제 순서) — WG-RL-12.
#   X01 Progress & Compress, X02 CLEAR: CartPole 과제 4개 (막대 길이·힘·중력 변경)
#   X03 CompoNet (SAC), X04 HyperCRL (hypernetwork 동역학 + MPPI): MountainCarContinuous 과제 4개 (engine power 변경)
# 예산 --steps = 전체 환경 step, 과제마다 같은 몫. 기록 = 현재 과제의 episode 반환.
# 끝에 모든 과제를 평가해 summary.json에 task_returns_final(과제별 평균 반환)과 avg_all_tasks를 붙인다 (망각 확인).

CRL_COMMON = '''

#@if game == "cp"
TASKS = [dict(length=0.5), dict(length=1.0), dict(length=0.25, force_mag=5.0), dict(gravity=15.0)]


def set_task(env, k):
    """CartPole 물리 변경: 막대 길이·밀어내는 힘·중력."""
    u = env.unwrapped
    u.gravity, u.length, u.force_mag = 9.8, 0.5, 10.0
    for key, v in TASKS[k].items():
        setattr(u, key, v)
    u.polemass_length = u.masspole * u.length
#@else
TASKS = [0.0015, 0.0011, 0.0021, 0.0013]                  # MountainCarContinuous engine power (기본 0.0015)


def set_task(env, k):
    env.unwrapped.power = float(TASKS[k])
#@endif


def run_episode(env, policy, k, max_steps=1000):
    """과제 k에서 policy(s) 한 episode (평가용, 학습 없음)."""
    set_task(env, k)
    s, _ = env.reset()
    ret = 0.0
    for _ in range(max_steps):
        s, r, terminated, truncated, _ = env.step(policy(s))
        ret += float(r)
        if terminated or truncated:
            break
    return ret


def write_cl(out_dir, scores, extra=None):
    """모든 과제 평가 결과를 summary.json에 붙인다."""
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(task_returns_final=[round(float(x), 2) for x in scores], avg_all_tasks=round(float(np.mean(scores)), 2), **(extra or {}))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
'''

# ---------------------------------------------------------------------------------------------- X01 P&C, X02 CLEAR (CartPole)
CRL_DISCRETE = CRL_COMMON + '''

#@if mode == "pc"
class KB(nn.Module):
    """knowledge base: 과제 공통 정책 (distillation + online EWC로만 학습)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.l1, self.l2, self.pi = nn.Linear(n, h), nn.Linear(h, h), nn.Linear(h, m)

    def forward(self, s):
        h1 = torch.tanh(self.l1(s))
        h2 = torch.tanh(self.l2(h1))
        return self.pi(h2), (h1, h2)


class Active(nn.Module):
    """active column: KB 은닉 특징을 lateral adaptor로 받는 actor-critic (과제마다 새로 만든다)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.l1, self.l2 = nn.Linear(n, h), nn.Linear(h, h)
        self.u1, self.u2 = nn.Linear(h, h, bias=False), nn.Linear(h, h, bias=False)
        self.pi, self.v = nn.Linear(h, m), nn.Linear(h, 1)

    def forward(self, s, kb_h):
        k1, k2 = (x.detach() for x in kb_h)
        h1 = torch.tanh(self.l1(s) + self.u1(k1))
        h2 = torch.tanh(self.l2(h1) + self.u2(k2))
        return self.pi(h2), self.v(h2).squeeze(-1)
#@else


class AC(nn.Module):
    """actor-critic (logits, V)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.pi, self.v = nn.Linear(h, m), nn.Linear(h, 1)

    def forward(self, s):
        x = self.body(s)
        return self.pi(x), self.v(x).squeeze(-1)


def vtrace(logp_pi, logp_mu, r, d, v, v_last, gamma, rho_bar=1.0, c_bar=1.0):
    """V-trace (Espeholt 2018). 입력 (T, B). 반환 vs (T, B), pg advantage (T, B)."""
    rho = torch.exp(logp_pi - logp_mu).clamp(max=rho_bar)
    c = torch.exp(logp_pi - logp_mu).clamp(max=c_bar)
    T = r.shape[0]
    v_next = torch.cat([v[1:], v_last[None]], 0)
    delta = rho * (r + gamma * (1 - d) * v_next - v)
    vs_minus_v, acc = torch.zeros_like(v), torch.zeros_like(v_last)
    for t in reversed(range(T)):
        acc = delta[t] + gamma * (1 - d[t]) * c[t] * acc
        vs_minus_v[t] = acc
    vs = v + vs_minus_v
    vs_next = torch.cat([vs[1:], v_last[None]], 0)
    adv = rho * (r + gamma * (1 - d) * vs_next - v)
    return vs.detach(), adv.detach()
#@endif


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = torch.device("cpu")                                    # 작은 MLP: CPU
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(rollout=32, segment=8, batch_segments=2)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], int(env.action_space.n)
    K, gamma, H = len(TASKS), cfg["gamma"], cfg["hidden"]
    per_task = total_steps // K
    t0, step = time.time(), 0
#@if mode == "pc"
    # [PC:input] knowledge base KB (policy), active column (actor-critic with lateral connections from KB)
    kb = KB(n, m, H)
    kb_opt = optim.Adam(kb.parameters(), lr=cfg["lr_kb"])
    fisher, theta_star = None, None
    # [PC:params] parameters
    # [PC:tasks] for each task k in the sequence
    for k in range(K):
        set_task(env, k)
        active = Active(n, m, H)
        opt = optim.Adam(active.parameters(), lr=cfg["lr"])
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        n_progress = int(per_task * cfg["progress_frac"])
        task_end = step + per_task if k < K - 1 else total_steps
        states = []
        # [PC:progress] progress: train the active column with A2C (n-step returns) on task k, KB frozen
        while step < task_end:
            S, A, R, D = [], [], [], []
            for _ in range(cfg["rollout"]):
                x = torch.as_tensor(s, dtype=torch.float32)[None]
                with torch.no_grad():
                    logits, _ = active(x, kb(x)[1])
                    a = int(torch.distributions.Categorical(logits=logits).sample())
                s2, r, terminated, truncated, _ = env.step(a)
                S.append(s), A.append(a), R.append(r), D.append(float(terminated))
                if step >= task_end - (per_task - n_progress):
                    states.append(s)
                step, ret, length = step + 1, ret + float(r), length + 1
                s = s2
                if terminated or truncated:
                    rec.episode(step, ret, length, is_success(terminated, r))
                    print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} ({time.time() - t0:.0f}s)", flush=True)
                    s, _ = env.reset()
                    ret, length = 0.0, 0
                if step >= task_end:
                    break
            Sx = torch.as_tensor(np.asarray(S), dtype=torch.float32)
            with torch.no_grad():
                x = torch.as_tensor(s, dtype=torch.float32)[None]
                boot = active(x, kb(x)[1])[1].item() if not D[-1] else 0.0
            G, g = np.zeros(len(R), np.float32), boot
            for t in reversed(range(len(R))):
                g = R[t] + gamma * g * (1 - D[t])
                G[t] = g
            logits, v = active(Sx, kb(Sx)[1])
            dist = torch.distributions.Categorical(logits=logits)
            adv = torch.as_tensor(G) - v.detach()
            loss = -(dist.log_prob(torch.as_tensor(A)) * adv).mean() + 0.5 * F.mse_loss(v, torch.as_tensor(G)) \\
                - cfg["entropy"] * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(active.parameters(), 0.5)
            opt.step()
        # [PC:compress] compress: distill the active policy into KB, KL(π_active ‖ π_KB) + online EWC penalty
        St = torch.as_tensor(np.asarray(states[-cfg["distill_states"]:]), dtype=torch.float32)
        with torch.no_grad():
            p_act = torch.softmax(active(St, kb(St)[1])[0], -1)
        for _ in range(cfg["distill_steps"]):
            j = torch.as_tensor(rng.integers(0, len(St), 256))
            logq = torch.log_softmax(kb(St[j])[0], -1)
            loss = (p_act[j] * (torch.log(p_act[j] + 1e-8) - logq)).sum(-1).mean()
            if fisher is not None:
                loss = loss + cfg["ewc"] * sum((f * (p - t) ** 2).sum() for f, p, t in zip(fisher, kb.parameters(), theta_star))
            kb_opt.zero_grad()
            loss.backward()
            kb_opt.step()
        # [PC:fisher] online EWC: F ← γ_F F + F_k (diagonal Fisher of KB on task-k states),  θ* ← θ_KB
        new_f = [torch.zeros_like(p) for p in kb.parameters()]
        for i in range(min(200, len(St))):
            logq = torch.log_softmax(kb(St[i:i + 1])[0], -1)[0]
            a = int(torch.distributions.Categorical(logits=logq).sample())
            kb.zero_grad()
            logq[a].backward()
            for f, p in zip(new_f, kb.parameters()):
                f += p.grad.detach() ** 2 / min(200, len(St))
        fisher = new_f if fisher is None else [cfg["ewc_gamma"] * f + nf for f, nf in zip(fisher, new_f)]
        theta_star = [p.detach().clone() for p in kb.parameters()]
        print(f"[{name}] task {k} compressed (distill KL={loss.item():.4f})", flush=True)

    def policy_of(k):
        return lambda s: int(torch.argmax(kb(torch.as_tensor(s, dtype=torch.float32)[None])[0]))
#@else
    # [PC:input] actor-critic π_θ, V_θ; replay of past segments with behavior logits and values
    net = AC(n, m, H)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
    T, B = cfg["segment"], cfg["batch_segments"]
    replay, seen = [], 0
    # [PC:params] parameters
    # [PC:tasks] for each task k in the sequence
    for k in range(K):
        set_task(env, k)
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        task_end = step + per_task if k < K - 1 else total_steps
        while step < task_end:
            # [PC:collect] collect B new segments of T steps with π_θ (store behavior logits μ and values)
            new = []
            for _ in range(B):
                seg = dict(s=[], a=[], r=[], d=[], logits=[], v=[])
                for _ in range(T):
                    with torch.no_grad():
                        logits, v = net(torch.as_tensor(s, dtype=torch.float32)[None])
                    a = int(torch.distributions.Categorical(logits=logits).sample())
                    s2, r, terminated, truncated, _ = env.step(a)
                    for key, val in zip(("s", "a", "r", "d", "logits", "v"), (s, a, r, float(terminated), logits[0].numpy(), v.item())):
                        seg[key].append(val)
                    step, ret, length = step + 1, ret + float(r), length + 1
                    s = s2
                    if terminated or truncated:
                        rec.episode(step, ret, length, is_success(terminated, r))
                        print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} replay={len(replay)} "
                              f"({time.time() - t0:.0f}s)", flush=True)
                        s, _ = env.reset()
                        ret, length = 0.0, 0
                        seg["d"][-1] = 1.0                           # 시간 절단도 segment 안에서는 끊는다
                seg["s_last"] = s
                seg = {key: np.asarray(val, np.float32) for key, val in seg.items()}
                new.append(seg)
                # reservoir sampling: 모든 과제의 segment가 같은 확률로 남는다
                seen += 1
                if len(replay) < cfg["replay_size"]:
                    replay.append(seg)
                else:
                    j = int(rng.integers(0, seen))
                    if j < cfg["replay_size"]:
                        replay[j] = seg
            # [PC:mix] batch = new segments + an equal number of replayed segments
            old = [replay[int(i)] for i in rng.integers(0, len(replay), B)]
            batch = new + old
            st = lambda key: torch.as_tensor(np.stack([b[key] for b in batch], 1))
            S, A, R, D, MU, VB = st("s"), st("a").long(), st("r"), st("d"), st("logits"), st("v")
            s_last = torch.as_tensor(np.stack([b["s_last"] for b in batch]))
            logits, v = net(S)
            with torch.no_grad():
                v_last = net(s_last)[1]
            logp = torch.log_softmax(logits, -1)
            logp_a = logp.gather(-1, A[..., None])[..., 0]
            logmu_a = torch.log_softmax(MU, -1).gather(-1, A[..., None])[..., 0]
            # [PC:vtrace] V-trace targets v_s and policy-gradient advantages (off-policy correction for replay)
            vs, adv = vtrace(logp_a.detach(), logmu_a, R, D, v.detach(), v_last, gamma)
            # [PC:loss] IMPALA loss + behavior cloning on replayed segments: KL(μ ‖ π) and (V − V_μ)²
            ent = -(logp.exp() * logp).sum(-1).mean()
            loss = -(logp_a * adv).mean() + 0.5 * F.mse_loss(v, vs) - cfg["entropy"] * ent
            mu_old = torch.softmax(MU[:, B:], -1)
            kl = (mu_old * (torch.log(mu_old + 1e-8) - logp[:, B:])).sum(-1).mean()
            loss = loss + cfg["policy_cloning"] * kl + cfg["value_cloning"] * F.mse_loss(v[:, B:], VB[:, B:])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 40.0)
            opt.step()

    def policy_of(k):
        return lambda s: int(torch.argmax(net(torch.as_tensor(s, dtype=torch.float32)[None])[0]))
#@endif
    # [PC:evaluate] after the last task: greedy evaluation on every task (forgetting)
    scores = [np.mean([run_episode(env, policy_of(k), k, 500) for _ in range(cfg["eval_episodes"])]) for k in range(K)]
    print(f"[{name}] final per-task returns {np.round(scores, 1).tolist()} avg={np.mean(scores):.1f}", flush=True)
    env.close()
    rec.close()
    write_cl(out_dir, scores)
'''

# ---------------------------------------------------------------------------------------------- X03 CompoNet (MCC, SAC)
CRL_COMPONET = CRL_COMMON + '''


class Module(nn.Module):
    """CompoNet 모듈: 이전 모듈들의 행동 평균을 attention으로 조합 + 내부 정책 (마지막 층 0으로 시작)."""

    def __init__(self, n, m, h, n_prev, d_att=32):
        super().__init__()
        self.n_prev, self.m = n_prev, m
        self.enc = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        if n_prev:
            self.q, self.k = nn.Linear(h, d_att), nn.Linear(m, d_att)
        self.internal = nn.Linear(h + m, 2 * m)
        nn.init.zeros_(self.internal.weight)
        nn.init.zeros_(self.internal.bias)

    def forward(self, s, prev):
        """prev: (B, n_prev, m) 이전 모듈의 tanh 전 평균. 반환 (평균, log std)."""
        h = self.enc(s)
        if self.n_prev:
            att = torch.softmax((self.q(h)[:, None, :] * self.k(prev)).sum(-1) / np.sqrt(self.q.out_features), -1)
            comp = (att[..., None] * prev).sum(1)
        else:
            comp = torch.zeros(s.shape[0], self.m, device=s.device)
        out = self.internal(torch.cat([h, comp], -1))
        mean = comp + out[:, :self.m]
        log_std = (out[:, self.m:] - 0.5).clamp(-5, 2)              # 처음 std ≈ e^-0.5
        return mean, log_std


class CompoActor(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.mods = nn.ModuleList(modules)

    def means(self, s, upto):
        """모듈 0..upto−1의 평균을 차례로 계산 (각 모듈은 자기 앞의 평균들을 본다)."""
        outs = []
        for j in range(upto):
            prev = torch.stack(outs, 1) if outs else None
            mean, _ = self.mods[j](s, prev)
            outs.append(mean.detach())
        return torch.stack(outs, 1) if outs else None

    def forward(self, s, k, deterministic=False):
        prev = self.means(s, k)
        mean, log_std = self.mods[k](s, prev)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        logp = (torch.distributions.Normal(mean, std).log_prob(u) - torch.log(1 - a ** 2 + 1e-6)).sum(-1)
        return a, logp


class Critic2(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(warmup=200, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    K, H = len(TASKS), cfg["hidden"]
    per_task = total_steps // K
    t0, step = time.time(), 0
    # [PC:input] growing actor: one CompoNet module per task (earlier modules frozen), SAC critics per task
    actor = CompoActor([]).to(device)
    # [PC:params] parameters
    # [PC:tasks] for each task k in the sequence
    for k in range(K):
        set_task(env, k)
        # [PC:new_module] add module k (attention over the outputs of modules 0..k−1), freeze earlier modules
        for p in actor.parameters():
            p.requires_grad_(False)
        actor.mods.append(Module(n, m, H, k).to(device))
        aopt = optim.Adam(actor.mods[k].parameters(), lr=cfg["lr"])
        critic = Critic2(n, m, H).to(device)
        target = copy.deepcopy(critic)
        copt = optim.Adam(critic.parameters(), lr=cfg["lr"])
        log_alpha = torch.full((1,), float(np.log(cfg["alpha0"])), device=device, requires_grad=True)
        alpha_opt = optim.Adam([log_alpha], lr=cfg["lr"])
        task_end = step + per_task if k < K - 1 else total_steps
        cap = task_end - step + 1
        S, A, R, S2, D = (np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32), np.zeros(cap, np.float32),
                          np.zeros((cap, n), np.float32), np.zeros(cap, np.float32))
        nb, local = 0, 0
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        while step < task_end:
            # [PC:act] a ~ π_k(· | s) (random during the warm-up of each task); store the transition
            if local < cfg["warmup"]:
                a = rng.uniform(-1, 1, m).astype(np.float32)
            else:
                with torch.no_grad():
                    a = actor(torch.as_tensor(s, dtype=torch.float32, device=device)[None], k)[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(a)
            S[nb], A[nb], R[nb], S2[nb], D[nb] = s, a, r, s2, float(terminated)
            nb, local, step = nb + 1, local + 1, step + 1
            s, ret, length = s2, ret + float(r), length + 1
            if terminated or truncated:
                rec.episode(step, ret, length, is_success(terminated, r))
                print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} alpha={log_alpha.exp().item():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                s, _ = env.reset()
                ret, length = 0.0, 0
            if nb < cfg["batch_size"]:
                continue
            # [PC:sac_update] SAC update of module k and the task critics
            idx = rng.integers(0, nb, cfg["batch_size"])
            f = lambda x: torch.as_tensor(x[idx], device=device)
            bs, ba, br, bs2, bd = f(S), f(A), f(R), f(S2), f(D)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = actor(bs2, k)
                q1t, q2t = target(bs2, a2)
                y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            q1, q2 = critic(bs, ba)
            closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            copt.zero_grad()
            closs.backward()
            copt.step()
            an, lp = actor(bs, k)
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

    def policy_of(k):
        def pol(s):
            with torch.no_grad():
                return actor(torch.as_tensor(s, dtype=torch.float32, device=device)[None], k, deterministic=True)[0][0].cpu().numpy()
        return pol

    # [PC:evaluate] after the last task: evaluate module k on task k for every k (earlier modules are frozen)
    scores = [np.mean([run_episode(env, policy_of(k), k) for _ in range(cfg["eval_episodes"])]) for k in range(K)]
    print(f"[{name}] final per-task returns {np.round(scores, 1).tolist()} avg={np.mean(scores):.1f}", flush=True)
    env.close()
    rec.close()
    write_cl(out_dir, scores)
'''

# ---------------------------------------------------------------------------------------------- X04 HyperCRL (MCC)
CRL_HYPER = CRL_COMMON + '''

DS = np.array([0.07, 0.003], np.float32)                        # Δ(x, v) 정규화 척도


class HyperNet(nn.Module):
    """과제 임베딩 e_k → 동역학 MLP (3 → h → h → 2)의 가중치."""

    def __init__(self, n_tasks, d_emb, h_dyn, h_hyper):
        super().__init__()
        self.shapes = [(h_dyn, 3), (h_dyn,), (h_dyn, h_dyn), (h_dyn,), (2, h_dyn), (2,)]
        self.n_out = int(sum(np.prod(s) for s in self.shapes))
        self.emb = nn.Parameter(torch.randn(n_tasks, d_emb) * 0.1)
        self.net = nn.Sequential(nn.Linear(d_emb, h_hyper), nn.ReLU(), nn.Linear(h_hyper, h_hyper), nn.ReLU(),
                                 nn.Linear(h_hyper, self.n_out))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)

    def weights(self, k):
        return self.net(self.emb[k])

    def dynamics(self, w, x):
        """x: (..., 3) = [pos, 10·vel, action] → 정규화 Δ(pos, vel)."""
        ps, i = [], 0
        for s in self.shapes:
            c = int(np.prod(s))
            ps.append(w[i:i + c].view(*s))
            i += c
        h = torch.relu(x @ ps[0].T + ps[1])
        h = torch.relu(h @ ps[2].T + ps[3])
        return h @ ps[4].T + ps[5]


def model_in(s, a):
    return torch.stack([s[..., 0], 10.0 * s[..., 1], a], -1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(K=16, horizon=20, train_steps=10)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    NT = len(TASKS)
    per_task = total_steps // NT
    ds = torch.as_tensor(DS, device=device)
    # [PC:input] hypernetwork H(e_k) → weights of the dynamics model f_k(s, a), task embeddings e_k, MPPI planner
    hyper = HyperNet(NT, cfg["d_emb"], cfg["h_dyn"], cfg["h_hyper"]).to(device)
    opt = optim.Adam(hyper.parameters(), lr=cfg["lr"])
    stored = {}
    # [PC:params] parameters
    t0, step = time.time(), 0

    def plan(s, w, mean):
        """MPPI: K 행동 열 (H step), 학습 모형으로 굴려 점수 = Σ (r̂ + c_E · 역학 에너지)."""
        K, Hh = cfg["K"], cfg["horizon"]
        eps = torch.randn(K, Hh, device=device) * cfg["sigma"]
        U = (mean[None] + eps).clamp(-1, 1)
        x = torch.as_tensor(s, dtype=torch.float32, device=device).repeat(K, 1)
        score, alive = torch.zeros(K, device=device), torch.ones(K, device=device)
        for t in range(Hh):
            d = hyper.dynamics(w, model_in(x, U[:, t])) * ds
            x = torch.stack([(x[:, 0] + d[:, 0]).clamp(-1.2, 0.6), (x[:, 1] + d[:, 1]).clamp(-0.07, 0.07)], -1)
            goal = (x[:, 0] >= 0.45).float()
            energy = 0.5 * x[:, 1] ** 2 + 0.0025 * torch.sin(3 * x[:, 0]) / 3
            score = score + alive * (-0.1 * U[:, t] ** 2 + 100 * goal + cfg["energy_coef"] * energy)
            alive = alive * (1 - goal)
        wts = torch.softmax((score - score.max()) / cfg["lam"], 0)
        new_mean = (wts[:, None] * U).sum(0)
        return new_mean

    # [PC:tasks] for each task k in the sequence
    for k in range(NT):
        set_task(env, k)
        data = []
        task_end = step + per_task if k < NT - 1 else total_steps
        first = True
        while step < task_end:
            # [PC:collect] episode on task k: random actions in the first episode, then MPPI with the model f_k = f(·; H(e_k))
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            mean = torch.zeros(cfg["horizon"], device=device)
            ret, length = 0.0, 0
            w = hyper.weights(k).detach()
            while True:
                if first:
                    a = float(rng.uniform(-1, 1))
                else:
                    with torch.no_grad():
                        mean = plan(s, w, mean)
                    a = float(mean[0])
                    mean = torch.cat([mean[1:], mean[-1:]])
                s2, r, terminated, truncated, _ = env.step(np.array([a], np.float32))
                data.append((s, a, s2))
                step, ret, length = step + 1, ret + float(r), length + 1
                s = s2
                if terminated or truncated or step >= task_end:
                    break
            first = False
            rec.episode(step, ret, length, is_success(terminated, r))
            # [PC:model_update] fit f_k on task-k data + hypernetwork regularizer β Σ_{j<k} ‖H(e_j) − W*_j‖²
            Sx = torch.as_tensor(np.array([d[0] for d in data]), dtype=torch.float32, device=device)
            Ax = torch.as_tensor(np.array([d[1] for d in data]), dtype=torch.float32, device=device)
            S2 = torch.as_tensor(np.array([d[2] for d in data]), dtype=torch.float32, device=device)
            Y = (S2 - Sx) / ds
            for _ in range(cfg["train_steps"]):
                j = torch.as_tensor(rng.integers(0, len(Sx), cfg["batch_size"]), device=device)
                pred = hyper.dynamics(hyper.weights(k), model_in(Sx[j], Ax[j]))
                loss = F.mse_loss(pred, Y[j])
                if stored:
                    loss = loss + cfg["beta"] * sum(((hyper.weights(i) - w_i) ** 2).sum() for i, w_i in stored.items())
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} length={length} step={step} model={loss.item():.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        # [PC:store] store W*_k = H(e_k) for the regularizer of later tasks
        stored[k] = hyper.weights(k).detach().clone()

    def policy_of(k):
        st = dict(mean=torch.zeros(cfg["horizon"], device=device))
        w = hyper.weights(k).detach()

        def pol(s):
            with torch.no_grad():
                st["mean"] = plan(s, w, st["mean"])
            a = float(st["mean"][0])
            st["mean"] = torch.cat([st["mean"][1:], st["mean"][-1:]])
            return np.array([a], np.float32)
        return pol

    # [PC:evaluate] after the last task: MPPI with each task's model f(·; H(e_k)) on every task (forgetting)
    scores = [np.mean([run_episode(env, policy_of(k), k) for _ in range(cfg["eval_episodes"])]) for k in range(NT)]
    print(f"[{name}] final per-task returns {np.round(scores, 1).tolist()} avg={np.mean(scores):.1f}", flush=True)
    env.close()
    rec.close()
    write_cl(out_dir, scores)
'''
