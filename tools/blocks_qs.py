# -*- coding: utf-8 -*-
# WG-RL-13: 새 트랙 Q (최적 제어: iLQR, DDP, MPPI) · S (학습 동역학: Neural ODE, HNN, Deep Koopman, Deep Kalman Filter, VRNN) 블록.
# Q는 학습하지 않는 계획(planning)이다: 모형 = 시뮬레이터 사본 (MuJoCo MjData 복사 / MountainCarContinuous는 같은 식의 numpy 구현).
# S는 보상을 쓰지 않는 동역학 학습이다: 판정 = 시험 구간의 H step 개루프(open-loop) 예측 오차.

# ====================================================================== Q: iLQR, DDP, MPPI
OPTCTL = '''
#@if game in ("ip", "hc")
import mujoco
#@endif


# ======================================================================
# 동역학 모형 (의사코드 Input): 시뮬레이터 사본. 상태 x = 시뮬레이터 전체 상태 (관측이 아님)
# ======================================================================
#@if game == "mcc"
class Model:
    """MountainCarContinuous와 같은 식 (gymnasium 구현). x = (위치, 속도), u ∈ [−1, 1]."""

    def __init__(self, env):
        self.power = float(env.unwrapped.power)
        self.lo, self.hi = np.array([-1.0]), np.array([1.0])

    def state(self, env):
        return np.asarray(env.unwrapped.state, dtype=np.float64).copy()

    def step(self, x, u):
        p, v = float(x[0]), float(x[1])
        force = min(max(float(u[0]), -1.0), 1.0)
        v = min(max(v + force * self.power - 0.0025 * np.cos(3 * p), -0.07), 0.07)
        p = min(max(p + v, -1.2), 0.6)
        if p == -1.2 and v < 0:
            v = 0.0
        return np.array([p, v])
#@if mode == "mppi"

    def rollout_cost(self, x, Us):
        """K개 행동열을 한꺼번에 (numpy 벡터화). 비용 = −보상 (목표 +100, −0.1u²) − 끝 상태의 역학적 에너지 × 1e4 (탐색 유도)."""
        K, H, _ = Us.shape
        p, v = np.full(K, x[0]), np.full(K, x[1])
        S, done = np.zeros(K), np.zeros(K, bool)
        for h in range(H):
            u = np.clip(Us[:, h, 0], -1.0, 1.0)
            v = np.clip(v + u * self.power - 0.0025 * np.cos(3 * p), -0.07, 0.07)
            p = np.clip(p + v, -1.2, 0.6)
            v = np.where((p == -1.2) & (v < 0), 0.0, v)
            reach = (p >= 0.45) & (v >= 0) & ~done
            S += np.where(done, 0.0, 0.1 * u ** 2) - 100.0 * reach
            done |= reach
        energy = 0.5 * v ** 2 + 0.0025 * np.sin(3 * p) / 3
        return S - 1e4 * energy * ~done
#@endif
#@else
class Model:
    """MuJoCo 사본: 같은 model, 따로 만든 MjData. x = (qpos, qvel), frame_skip번 mj_step."""

    def __init__(self, env):
        u = env.unwrapped
        self.m, self.d, self.fs, self.nq = u.model, mujoco.MjData(u.model), u.frame_skip, u.model.nq
        self.lo, self.hi = u.model.actuator_ctrlrange[:, 0].copy(), u.model.actuator_ctrlrange[:, 1].copy()
        self.dt = u.model.opt.timestep * u.frame_skip

    def state(self, env):
        d = env.unwrapped.data
        return np.concatenate([d.qpos, d.qvel]).astype(np.float64)

    def step(self, x, u):
        d = self.d
        d.qpos[:] = x[:self.nq]
        d.qvel[:] = x[self.nq:]
        d.ctrl[:] = np.clip(u, self.lo, self.hi)
        for _ in range(self.fs):
            mujoco.mj_step(self.m, d)
        return np.concatenate([d.qpos, d.qvel])
#@if mode == "mppi"

    def rollout_cost(self, x, Us):
        K, H, _ = Us.shape
        S = np.zeros(K)
        for k in range(K):
            xk = x
            for h in range(H):
                x2 = self.step(xk, Us[k, h])
#@if game == "ip"
                # InvertedPendulum: 막대 각도·위치·속도의 2차 비용 + 쓰러짐(|θ| > 0.2) 벌점
                S[k] += (10 * x2[1] ** 2 + x2[0] ** 2 + 0.1 * x2[3] ** 2 + 0.1 * x2[2] ** 2 + 1e-3 * float(Us[k, h] @ Us[k, h])
                         + (1000.0 if abs(x2[1]) > 0.2 else 0.0))
#@else
                # HalfCheetah: 비용 = −보상 (앞 방향 속도 − 0.1 |u|²)
                S[k] -= (x2[0] - xk[0]) / self.dt - 0.1 * float(Us[k, h] @ Us[k, h])
#@endif
                xk = x2
        return S
#@endif
#@endif
#@if mode in ("ilqr", "ddp")


class QuadCost:
    """l(x, u) = (x − x*)ᵀQ(x − x*) + uᵀRu,  끝 비용 (x_T − x*)ᵀQ_f(x_T − x*)."""

    def __init__(self, Q, R, Qf, xg):
        self.Q, self.R, self.Qf, self.xg = np.diag(Q), np.diag(R), np.diag(Qf), np.asarray(xg, dtype=np.float64)

    def total(self, X, U):
        e = X - self.xg
        return float(np.einsum("ti,ij,tj->", e[:-1], self.Q, e[:-1]) + np.einsum("ti,ij,tj->", U, self.R, U) + e[-1] @ self.Qf @ e[-1])


def jacobians(model, x, u, eps):
    """유한 차분: A = ∂f/∂x, B = ∂f/∂u."""
    f0 = model.step(x, u)
    n, m = len(x), len(u)
    A, B = np.empty((n, n)), np.empty((n, m))
    for i in range(n):
        d = np.zeros(n)
        d[i] = eps
        A[:, i] = (model.step(x + d, u) - f0) / eps
    for j in range(m):
        d = np.zeros(m)
        d[j] = eps
        B[:, j] = (model.step(x, u + d) - f0) / eps
    return A, B
#@if mode == "ddp"


def second_order(model, x, u, eps, A, B):
    """DDP: 동역학의 2차 미분 f_xx, f_ux, f_uu (야코비안의 유한 차분, 간격 10·eps)."""
    n, m, h = len(x), len(u), 10 * eps
    fxx, fux, fuu = np.empty((n, n, n)), np.empty((n, m, n)), np.empty((n, m, m))
    for i in range(n):
        d = np.zeros(n)
        d[i] = h
        A2, B2 = jacobians(model, x + d, u, eps)
        fxx[:, :, i], fux[:, :, i] = (A2 - A) / h, (B2 - B) / h
    for j in range(m):
        d = np.zeros(m)
        d[j] = h
        _, B2 = jacobians(model, x, u + d, eps)
        fuu[:, :, j] = (B2 - B) / h
    return fxx, fux, fuu
#@endif


def simulate(model, x0, U):
    X = np.empty((len(U) + 1, len(x0)))
    X[0] = x0
    for t in range(len(U)):
        X[t + 1] = model.step(X[t], U[t])
    return X


def optimize(model, cost, x0, U, cfg):
    """iLQR/DDP 반복 (의사코드 rollout → derivs → backward → forward를 iters번). 주석의 단계 이름은 의사코드와 같다."""
    T, m = U.shape
    X = simulate(model, x0, U)                                   # rollout
    J = cost.total(X, U)
    mu = cfg["mu"]
    for _ in range(cfg["iters"]):
        D = [jacobians(model, X[t], U[t], cfg["fd_eps"]) for t in range(T)]          # derivs
#@if mode == "ddp"
        S2 = [second_order(model, X[t], U[t], cfg["fd_eps"], *D[t]) for t in range(T)]
#@endif
        while True:                                              # backward (Q_uu가 양의 정부호가 될 때까지 μ를 키운다)
            Vx, Vxx = 2 * cost.Qf @ (X[T] - cost.xg), 2 * cost.Qf
            ks, Ks, ok = [None] * T, [None] * T, True
            for t in reversed(range(T)):
                A, B = D[t]
                Qx = 2 * cost.Q @ (X[t] - cost.xg) + A.T @ Vx
                Qu = 2 * cost.R @ U[t] + B.T @ Vx
                Qxx = 2 * cost.Q + A.T @ Vxx @ A
                Quu = 2 * cost.R + B.T @ Vxx @ B + mu * np.eye(m)
                Qux = B.T @ Vxx @ A
#@if mode == "ddp"
                fxx, fux, fuu = S2[t]                            # DDP: V_x · f의 2차 항
                Qxx = Qxx + np.tensordot(Vx, fxx, 1)
                Qux = Qux + np.tensordot(Vx, fux, 1)
                Quu = Quu + np.tensordot(Vx, fuu, 1)
#@endif
                try:
                    np.linalg.cholesky(Quu)
                except np.linalg.LinAlgError:
                    ok = False
                    break
                k, K = -np.linalg.solve(Quu, Qu), -np.linalg.solve(Quu, Qux)
                Vx = Qx + K.T @ Quu @ k + K.T @ Qu + Qux.T @ k
                Vxx = Qxx + K.T @ Quu @ K + K.T @ Qux + Qux.T @ K
                Vxx = 0.5 * (Vxx + Vxx.T)
                ks[t], Ks[t] = k, K
            if ok:
                break
            mu *= 10.0
        for alpha in cfg["line_search"]:                         # forward (비용이 줄면 받아들임)
            Xn, Un = np.empty_like(X), np.empty_like(U)
            Xn[0] = x0
            for t in range(T):
                Un[t] = np.clip(U[t] + alpha * ks[t] + Ks[t] @ (Xn[t] - X[t]), model.lo, model.hi)
                Xn[t + 1] = model.step(Xn[t], Un[t])
            Jn = cost.total(Xn, Un)
            if Jn < J:
                X, U, J = Xn, Un, Jn
                break
    return U, J
#@endif


def baseline_random(seed, episodes):
    """의사코드 밖: 무작위 행동의 평균 반환 (정규화 점수의 0점)."""
    env = make_env()
    env.action_space.seed(seed + 777)
    rets = []
    for k in range(episodes):
        env.reset(seed=seed + 20_000 + k)
        ret = 0.0
        while True:
            _, r, terminated, truncated, _ = env.step(env.action_space.sample())
            ret += float(r)
            if terminated or truncated:
                break
        rets.append(ret)
    env.close()
    return float(np.mean(rets))


# ======================================================================
# train(): 의사코드 순서 (계획만, 학습 없음; --steps = 환경 step 예산)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    rec = Recorder(out_dir, name, seed)
    t0 = time.time()
#@if mode == "mppi"
    if total_steps <= 2600:                                       # 스모크 축소 (표본 수만 줄임)
        cfg["samples"] = max(8, cfg["samples"] // 4)
#@endif
    env.reset(seed=seed)
    # [PC:input] model = copy of the simulator
    model = Model(env)
#@if mode in ("ilqr", "ddp")
    cost = QuadCost(cfg["Q"], cfg["R"], cfg["Qf"], cfg["x_goal"])
#@endif
    # [PC:params] parameters
    m = len(model.lo)
    step, first = 0, True
    # [PC:loop] episodes
    while step < total_steps:
        if not first:
            env.reset()
        first = False
        x = model.state(env)
        # [PC:init] initial nominal controls
#@if mode in ("ilqr", "ddp")
        U = np.zeros((cfg["horizon"], m))
#@if game == "mcc"
        cands = [U] + [np.repeat(rng.choice([-1.0, 1.0], (cfg["horizon"] // 20 + 1, m)), 20, 0)[:cfg["horizon"]]
                       for _ in range(cfg["init_candidates"])]
        short = dict(cfg, iters=2)
        U = min((optimize(model, cost, x, c, short) for c in cands), key=lambda p: p[1])[0]
#@endif
#@else
        U = np.zeros((cfg["horizon"], m))
#@endif
        ret, length = 0.0, 0
        # [PC:t_loop] each step of the episode
        while True:
            x = model.state(env)
#@if mode in ("ilqr", "ddp")
            # [PC:rollout] rollout of the nominal controls
            # [PC:derivs] derivatives along the trajectory
            # [PC:backward] backward pass
            # [PC:forward] forward pass with line search
            U, J = optimize(model, cost, x, U, cfg)
#@else
            # [PC:sample] K noisy control sequences
            eps = rng.normal(0.0, cfg["sigma"], (cfg["samples"], cfg["horizon"], m))
            Us = np.clip(U + eps, model.lo, model.hi)
            # [PC:rollout] simulate every sequence, total cost
            S = model.rollout_cost(x, Us)
            # [PC:weights] exponential weights
            w = np.exp(-(S - S.min()) / cfg["temperature"])
            w /= w.sum()
            # [PC:update] weighted update of the nominal sequence
            U = U + np.einsum("k,khm->hm", w, Us - U)
#@endif
            # [PC:act] apply the first control, shift
            _, r, terminated, truncated, _ = env.step(U[0].astype(np.float32))
            U = np.vstack([U[1:], U[-1:] if cfg["shift_keep_last"] else np.zeros((1, m))])
            ret += float(r)
            length += 1
            step += 1
            if terminated or truncated:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] episode {len(rec.returns)} return={ret:.2f} length={length} step={step} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    # 의사코드 밖: 정규화 점수 = 100 × (반환 − 무작위) / (reward_threshold − 무작위). 학습 확인은 normalized >= 50 (계획만 하므로)
    rnd = baseline_random(seed, cfg["random_episodes"])
    final = float(np.mean(rec.returns[-100:]))
    extra = dict(random_return=round(rnd, 3), reference=rec.threshold,
                 normalized=round(100 * (final - rnd) / (rec.threshold - rnd), 2))
    print(f"[{name}] random={rnd:.2f} reference(threshold)={rec.threshold} normalized={extra['normalized']}", flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
'''

# ====================================================================== S: 학습 동역학 (Neural ODE, HNN, Deep Koopman, DKF, VRNN)
LDYN = '''

# ======================================================================
# 자료 (의사코드 collect): episode 단위로 모아 마지막 10% episode를 시험 자료로
# ======================================================================
def collect(env, n_steps, seed):
    """InvertedPendulum: 잡음 섞인 규칙 정책 u = clip(K·s + N(0, σ²)) (규칙만 쓰면 너무 단조롭고 무작위만 쓰면 곧 쓰러짐).
    HalfCheetah: 균일 무작위 행동. episode 목록 [(S (T+1, n), A (T, m))]을 돌려준다."""
    rng = np.random.default_rng(seed)
    lo, hi = env.action_space.low, env.action_space.high
    eps, got, first = [], 0, True
    while got < n_steps:
        s, _ = env.reset(seed=seed if first else None)
        first = False
        S, A = [s], []
        while True:
#@if game == "ip"
            a = np.clip(np.array([0.5, 8.0, 0.5, 1.0]) @ s + rng.normal(0.0, CFG["policy_noise"]), lo, hi)
#@else
            a = rng.uniform(lo, hi)
#@endif
            a = np.asarray(a, dtype=np.float32).reshape(lo.shape)
            s, _, terminated, truncated, _ = env.step(a)
            S.append(s)
            A.append(a)
            got += 1
            if terminated or truncated or got >= n_steps:
                break
        eps.append((np.asarray(S, np.float32), np.asarray(A, np.float32)))
    return eps


def segments(eps, length, stride):
    """길이 length의 (상태 length개, 행동 length − 1개) 구간."""
    Ss, As = [], []
    for S, A in eps:
        for i in range(0, len(S) - length + 1, stride):
            Ss.append(S[i:i + length])
            As.append(A[i:i + length - 1])
    return np.asarray(Ss, np.float32), np.asarray(As, np.float32)


def mlp(i, o, h, act=nn.ELU):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, h), act(), nn.Linear(h, o))
#@if method in ("node", "hnn")


def rk4(f, s, a):
    """고정 간격 Runge-Kutta 4 (시간 단위 = 환경 1 step, 정규화 좌표)."""
    k1 = f(s, a)
    k2 = f(s + 0.5 * k1, a)
    k3 = f(s + 0.5 * k2, a)
    k4 = f(s + k3, a)
    return s + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
#@endif


# ======================================================================
# 모형 (의사코드 Input)
# ======================================================================
#@if method == "node"
class Model(nn.Module):
    """Neural ODE: ds/dt = f_θ(s, a), 한 step = RK4 적분."""

    def __init__(self, n, m, cfg):
        super().__init__()
        self.f = mlp(n + m, n, cfg["hidden"], nn.Tanh)

    def field(self, s, a):
        return self.f(torch.cat([s, a], -1)) * 0.1

    def step(self, s, a):
        return rk4(self.field, s, a)

    def loss(self, S, A):
        """k step 펼친 예측 오차 (모형 자신의 예측을 다시 입력)."""
        s, err = S[:, 0], 0.0
        for t in range(A.shape[1]):
            s = self.step(s, A[:, t])
            err = err + ((s - S[:, t + 1]) ** 2).mean()
        return err / A.shape[1]
#@elif method == "hnn"
class Model(nn.Module):
    """HNN (제어 입력이 있는 port-Hamiltonian 형태): s = (q, p), H_θ(q, p) 스칼라,
    dq/dt = ∂H/∂p,  dp/dt = −∂H/∂q − r ⊙ ∂H/∂p + G_θ(q) a   (r ≥ 0: 학습한 감쇠).
    p는 관측의 일반화 속도(정규화)로 대신한다 (정확한 정준 운동량이 아님)."""

    def __init__(self, n, m, cfg):
        super().__init__()
        self.k = n // 2
        self.H = mlp(n, 1, cfg["hidden"], nn.Tanh)
        self.G = mlp(self.k, self.k * m, cfg["hidden"], nn.Tanh)
        self.log_r = nn.Parameter(torch.full((self.k,), -3.0))
        self.m = m

    def field(self, s, a):
        with torch.enable_grad():
            s_ = s if s.requires_grad else s.detach().requires_grad_(True)
            dH = torch.autograd.grad(self.H(s_).sum(), s_, create_graph=True)[0]
        dHq, dHp = dH[:, :self.k], dH[:, self.k:]
        q = s[:, :self.k]
        force = (self.G(q).view(-1, self.k, self.m) @ a.unsqueeze(-1)).squeeze(-1)
        return torch.cat([dHp, -dHq - self.log_r.exp() * dHp + force], -1) * 0.1

    def step(self, s, a):
        return rk4(self.field, s, a)

    def loss(self, S, A):
        s, err = S[:, 0], 0.0
        for t in range(A.shape[1]):
            s = self.step(s, A[:, t])
            err = err + ((s - S[:, t + 1]) ** 2).mean()
        return err / A.shape[1]
#@elif method == "koopman"
class Model(nn.Module):
    """Deep Koopman: z = φ(s) (상태를 포함: z = [s, φ'(s)]), z' = K z + B a (선형), ŝ = ψ(z)."""

    def __init__(self, n, m, cfg):
        super().__init__()
        self.n, d = n, cfg["latent"]
        self.enc = mlp(n, d - n, cfg["hidden"])
        self.dec = mlp(d, n, cfg["hidden"])
        self.K = nn.Linear(d, d, bias=False)
        self.B = nn.Linear(m, d, bias=False)
        nn.init.eye_(self.K.weight)
        self.w_lin = cfg["w_linear"]

    def encode(self, s):
        return torch.cat([s, self.enc(s)], -1)

    def step_latent(self, z, a):
        return self.K(z) + self.B(a)

    def step(self, s, a):
        return self.dec(self.step_latent(self.encode(s), a))

    def loss(self, S, A):
        """재구성 + k step 선형 예측(복원 공간) + 선형성 (잠재에서 φ(s_{t+k})와 일치)."""
        z = self.encode(S[:, 0])
        rec = ((self.dec(z) - S[:, 0]) ** 2).mean()
        pred = lin = 0.0
        for t in range(A.shape[1]):
            z = self.step_latent(z, A[:, t])
            pred = pred + ((self.dec(z) - S[:, t + 1]) ** 2).mean()
            lin = lin + ((z - self.encode(S[:, t + 1])) ** 2).mean()
        k = A.shape[1]
        return rec + pred / k + self.w_lin * lin / k
#@elif method == "dkf"
class Model(nn.Module):
    """Deep Kalman Filter: p(z_t | z_{t−1}, a_{t−1}) = N(μ_tr, σ_tr) (게이트 전이), p(s_t | z_t) = N(μ_em(z_t), σ_s),
    추론 q(z_t | z_{t−1}, s_{t:T}) = 역방향 GRU + combiner (Krishnan 2017의 ST-L)."""

    def __init__(self, n, m, cfg):
        super().__init__()
        h, d = cfg["hidden"], cfg["latent"]
        self.d = d
        self.gate = mlp(d + m, d, h)
        self.prop = mlp(d + m, d, h)
        self.lin = nn.Linear(d + m, d)
        self.tr_std = mlp(d + m, d, h)
        self.em = mlp(d, n, h)
        self.log_sig_s = nn.Parameter(torch.zeros(n) - 1.0)
        self.rnn = nn.GRU(n, h, batch_first=True)
        self.comb = nn.Linear(d, h)
        self.q_out = nn.Linear(h, 2 * d)
        self.z0 = nn.Parameter(torch.zeros(d))

    def transition(self, z, a):
        x = torch.cat([z, a], -1)
        g = torch.sigmoid(self.gate(x))
        mu = (1 - g) * self.lin(x) + g * self.prop(x)
        return mu, F.softplus(self.tr_std(x)) + 1e-3

    def infer(self, S, A, sample=True):
        """역방향 GRU로 s_{t:T}를 요약, combiner h = ½(tanh(W z_{t−1}) + h_back). z_t ~ q. KL 합도 함께."""
        Bn, T, _ = S.shape
        hb = self.rnn(torch.flip(S, [1]))[0].flip(1)
        z = self.z0.expand(Bn, -1)
        kl, zs = 0.0, []
        for t in range(T):
            hc = 0.5 * (torch.tanh(self.comb(z)) + hb[:, t])
            mu_q, ls_q = self.q_out(hc).chunk(2, -1)
            sd_q = F.softplus(ls_q) + 1e-3
            if t == 0:
                mu_p, sd_p = torch.zeros_like(mu_q), torch.ones_like(sd_q)
            else:
                mu_p, sd_p = self.transition(z, A[:, t - 1])
            kl = kl + (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2) - 0.5).sum(-1).mean()
            z = mu_q + sd_q * torch.randn_like(sd_q) if sample else mu_q
            zs.append(z)
        return torch.stack(zs, 1), kl

    def loss(self, S, A):
        """음의 ELBO / T = −E_q[log p(s_t | z_t)] + KL(q ‖ p)."""
        Z, kl = self.infer(S, A)
        sig = self.log_sig_s.exp()
        nll = (0.5 * ((S - self.em(Z)) / sig) ** 2 + self.log_sig_s).sum(-1).mean()
        return (nll * S.shape[1] + kl) / S.shape[1]

    def predict(self, Sc, A, H):
        """앞 C step으로 z_{C−1} 추론(평균) → 전이 평균으로 H step → 방출 평균."""
        Z, _ = self.infer(Sc, A, sample=False)
        z, C, out = Z[:, -1], Sc.shape[1], []
        for h in range(H):
            z, _ = self.transition(z, A[:, C - 1 + h])
            out.append(self.em(z))
        return torch.stack(out, 1)
#@elif method == "vrnn"
class Model(nn.Module):
    """VRNN: h_t = GRU(h_{t−1}, [φ_s(s_t), φ_z(z_t), a_t]); prior p(z_t | h_{t−1}), 추론 q(z_t | s_t, h_{t−1}),
    생성 p(s_t | z_t, h_{t−1}). 행동은 순환 입력으로 넣는다 (행동 조건부 VRNN)."""

    def __init__(self, n, m, cfg):
        super().__init__()
        h, d = cfg["hidden"], cfg["latent"]
        self.h, self.d = h, d
        self.phi_s, self.phi_z = mlp(n, h, h), mlp(d, h, h)
        self.prior = mlp(h, 2 * d, h)
        self.post = mlp(2 * h, 2 * d, h)
        self.dec = mlp(2 * h, n, h)
        self.log_sig_s = nn.Parameter(torch.zeros(n) - 1.0)
        self.cell = nn.GRUCell(2 * h + m, h)

    @staticmethod
    def gauss(x):
        mu, ls = x.chunk(2, -1)
        return mu, F.softplus(ls) + 1e-3

    def loss(self, S, A):
        Bn, T, _ = S.shape
        h = S.new_zeros(Bn, self.h)
        kl = nll = 0.0
        sig = self.log_sig_s.exp()
        for t in range(T):
            xs = self.phi_s(S[:, t])
            mu_p, sd_p = self.gauss(self.prior(h))
            mu_q, sd_q = self.gauss(self.post(torch.cat([xs, h], -1)))
            z = mu_q + sd_q * torch.randn_like(sd_q)
            zs = self.phi_z(z)
            s_hat = self.dec(torch.cat([zs, h], -1))
            nll = nll + (0.5 * ((S[:, t] - s_hat) / sig) ** 2 + self.log_sig_s).sum(-1).mean()
            kl = kl + (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2) - 0.5).sum(-1).mean()
            if t < T - 1:
                h = self.cell(torch.cat([xs, zs, A[:, t]], -1), h)
        return (nll + kl) / T

    def predict(self, Sc, A, H):
        """앞 C step은 추론 q로 h를 갱신 → 이후 prior 평균 z, 생성 평균 ŝ를 다음 입력으로 (H step)."""
        Bn, C, _ = Sc.shape
        h = Sc.new_zeros(Bn, self.h)
        for t in range(C):
            xs = self.phi_s(Sc[:, t])
            mu_q, _ = self.gauss(self.post(torch.cat([xs, h], -1)))
            h = self.cell(torch.cat([xs, self.phi_z(mu_q), A[:, t]], -1), h)
        out = []
        for k in range(H):
            mu_p, _ = self.gauss(self.prior(h))
            zs = self.phi_z(mu_p)
            s_hat = self.dec(torch.cat([zs, h], -1))
            out.append(s_hat)
            if k < H - 1:
                h = self.cell(torch.cat([self.phi_s(s_hat), zs, A[:, C + k]], -1), h)
        return torch.stack(out, 1)
#@endif


@torch.no_grad()
def open_loop_error(model, S, A, C, H):
    """시험 구간: 앞 C 상태를 보고 다음 H 상태를 행동만으로 예측 (정규화 좌표 MSE, H step 평균)."""
    model.eval()
#@if method in ("dkf", "vrnn")
    pred = model.predict(S[:, :C], A, H)
#@else
    s, out = S[:, C - 1], []
    for h in range(H):
        s = model.step(s, A[:, C - 1 + h])
        out.append(s)
    pred = torch.stack(out, 1)
#@endif
    model.train()
    return float(((pred - S[:, C:C + H]) ** 2).mean())


# ======================================================================
# train(): 의사코드 순서 (--steps = gradient step 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if total_steps <= 2600:                                       # 스모크 축소 (자료 양만 줄임)
        cfg["data_steps"] = 5000
    env = make_env()
    env.action_space.seed(seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    # [PC:input] model
    model = Model(n, m, cfg).to(device)
    # [PC:params] parameters
    C, H, L = cfg["context"], cfg["horizon"], cfg["context"] + cfg["horizon"]
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC:collect] episodes, the last 10% held out
    eps = collect(env, cfg["data_steps"], seed)
    env.close()
    n_test = max(1, len(eps) // 10)
    tr_eps, te_eps = eps[:-n_test], eps[-n_test:]
    # [PC:normalize] normalization from the training episodes
    allS = np.concatenate([S for S, _ in tr_eps])
    mu, sd = allS.mean(0), allS.std(0) + 1e-6
    a_scale = env.action_space.high.astype(np.float32)
    norm = lambda SA: (to_t((SA[0] - mu) / sd, device), to_t(SA[1] / a_scale, device))
#@if method in ("dkf", "vrnn")
    Str, Atr = norm(segments(tr_eps, L, cfg["stride"]))
#@else
    Str, Atr = norm(segments(tr_eps, cfg["unroll"] + 1, cfg["stride"]))
#@endif
    Ste, Ate = norm(segments(te_eps, L, L))
    if len(Ste) == 0:                                             # 시험 episode가 짧으면 학습 episode 끝부분을 쓴다
        Ste, Ate = norm(segments(eps[-3:], L, L))
    Ste, Ate = Ste[:cfg["test_segments"]], Ate[:cfg["test_segments"]]
    baseline = float(((Ste[:, C:C + H] - Ste[:, C - 1:C]) ** 2).mean())        # 마지막 관측을 그대로 (변화 없음)
    initial = open_loop_error(model, Ste, Ate, C, H)
    print(f"[data] train segments={len(Str)} test segments={len(Ste)} baseline(no change)={baseline:.4f} initial={initial:.4f}", flush=True)
    log = [(0, None, initial)]
    rng = np.random.default_rng(seed)
    # [PC:loop] gradient steps
    for k in range(1, total_steps + 1):
        # [PC:batch] minibatch of segments
        idx = torch.as_tensor(rng.integers(0, len(Str), cfg["batch_size"]), device=device)
        # [PC:loss] model loss
        loss = model.loss(Str[idx], Atr[idx])
        # [PC:grad_step] gradient step
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        # [PC:eval] held-out H-step open-loop error
        if k % cfg["eval_every"] == 0 or k == total_steps:
            err = open_loop_error(model, Ste, Ate, C, H)
            log.append((k, float(loss), err))
            print(f"[{name}] step={k} loss={float(loss):.4f} open_loop_mse={err:.4f} (baseline {baseline:.4f}) {time.time() - t0:.0f}s", flush=True)
    # [PC:report] report
    final = log[-1][2]
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["grad_step", "train_loss", "open_loop_mse"])
        w.writerows(log)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    finish(out_dir, dict(name=name, seed=seed, grad_steps=total_steps, data_steps=cfg["data_steps"], context=C, horizon=H,
                         initial_loss=round(initial, 6), final_loss=round(final, 6), baseline_loss=round(baseline, 6),
                         wall_sec=round(time.time() - t0, 1)))
'''
