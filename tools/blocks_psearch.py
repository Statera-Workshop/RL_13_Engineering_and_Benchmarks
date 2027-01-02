# -*- coding: utf-8 -*-
# WG-RL-13 rl35: 트랙 V 정책 탐색 (소량 시행) — V01 REPS, V02 PoWER, V03 PI², V04 GP-BO (WG-RL-04, InvertedPendulum·MountainCarCont).
# 모두 파라미터 공간 episodic 탐색 (numpy, CPU). 정책: IP a = clip(θᵀs, ±3), MCC a = tanh(θᵀ[x, 10v, 1]).
# 예산 --steps = 환경 step 수. 기록 = 표본 episode 반환 + 반복마다 평균 파라미터 μ의 평가 episode (평가 episode를 기록에 씀).

PSEARCH = '''

def features(s):
#@if game == "ip"
    return np.asarray(s, np.float64)
#@else
    return np.array([s[0], 10.0 * s[1], 1.0])
#@endif


def act(theta, s):
#@if game == "ip"
    return np.clip([theta @ features(s)], -3.0, 3.0).astype(np.float32)
#@else
    return np.array([np.tanh(theta @ features(s))], np.float32)
#@endif


def rollout(env, theta, budget):
    """정책 θ로 한 episode. 반환 (return, step 수). budget step을 넘으면 거기서 자름."""
    s, _ = env.reset(seed=int(np.random.randint(1 << 30)))
    ret, n = 0.0, 0
    while True:
        s, r, terminated, truncated, _ = env.step(act(theta, s))
        ret, n = ret + float(r), n + 1
        if terminated or truncated or n >= budget:
            return ret, n, terminated, r


#@if mode == "reps"
def reps_weights(R, eps):
    """episodic REPS: 쌍대 g(η) = ηε + η log mean exp((R − max R)/η) + max R 를 η > 0에서 최소화 → w ∝ exp(R/η)."""
    Rm = R - R.max()

    def g(log_eta):
        eta = np.exp(log_eta)
        return eta * eps + eta * np.log(np.mean(np.exp(Rm / eta)) + 1e-300)

    lo, hi = -10.0, 10.0                                  # 1차원 볼록 → 황금 분할 탐색 (log η)
    for _ in range(80):
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if g(a) < g(b):
            hi = b
        else:
            lo = a
    eta = np.exp(0.5 * (lo + hi))
    w = np.exp(Rm / eta)
    return w / w.sum(), eta
#@endif
#@if mode == "gpbo"


class GP:
    """SE 커널 GP (입력 정규화 없음, 길이 척도는 고정 격자에서 주변 우도 최대)."""

    def fit(self, X, y):
        self.X, self.mu, self.sd = X, y.mean(), y.std() + 1e-6
        yn = (y - self.mu) / self.sd
        best = None
        for ell in (0.3, 0.6, 1.0, 2.0, 4.0):
            K = self.k(X, X, ell) + 1e-2 * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            al = np.linalg.solve(L.T, np.linalg.solve(L, yn))
            nll = 0.5 * yn @ al + np.log(np.diag(L)).sum()
            if best is None or nll < best[0]:
                best = (nll, ell, L, al)
        _, self.ell, self.L, self.al = best

    @staticmethod
    def k(A, B, ell):
        d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * d / ell ** 2)

    def predict(self, Z):
        ks = self.k(Z, self.X, self.ell)
        m = ks @ self.al
        v = np.linalg.solve(self.L, ks.T)
        var = np.clip(1.0 - (v ** 2).sum(0), 1e-9, None)
        return self.mu + self.sd * m, self.sd * np.sqrt(var)


def expected_improvement(m, s, best, xi=0.01):
    from math import erf, sqrt, pi
    z = (m - best - xi) / s
    cdf = 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))
    pdf = np.exp(-0.5 * z ** 2) / sqrt(2 * pi)
    return (m - best - xi) * cdf + s * pdf
#@endif


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(n_samples=min(cfg.get("n_samples", 4), 4), max_episode=300, n_cand=200)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    d = len(features(env.reset(seed=seed)[0]))
    # [PC:input] parametric policy π_θ, search distribution over θ
    mu = np.zeros(d)
#@if mode in ("reps", "power", "pi2")
    sigma = np.full(d, cfg["sigma0"])
    cov = np.diag(sigma ** 2)
#@endif
    # [PC:params] parameters
    step, it, t0 = 0, 0, time.time()
#@if mode == "power"
    memory = []                                                   # (θ, return) 중요도 표본 기억
#@endif
#@if mode == "gpbo"
    X, Y = [], []
    lo, hi = -cfg["box"], cfg["box"]
#@endif
    # [PC:loop] for each iteration
    while step < total_steps:
        it += 1
        budget = cfg["max_episode"]
#@if mode == "gpbo"
        # [PC:propose] θ ← argmax EI(θ) over random candidates (random θ for the first n_init evaluations)
        if len(X) < cfg["n_init"]:
            th = rng.uniform(lo, hi, d)
        elif len(X) >= cfg["max_evals"]:
            # rl37: 평가 횟수 상한 뒤에는 지금까지 최선 θ만 실행 (짧게 실패하는 episode가 많으면 평가가 수만 번이 됨: rl35 IP)
            th = best_theta
        else:
            # rl37: GP 자료 상한 (최고 반환 절반 + 최근 절반). 상한이 없으면 n³ 비용으로 PC에서 수 시간~하루 (rl35 MCC 정지)
            Xa, Ya = np.asarray(X), np.asarray(Y)
            if len(Ya) > cfg["max_data"]:
                h = cfg["max_data"] // 2
                keep = np.unique(np.concatenate([np.argsort(-Ya)[:h], np.arange(len(Ya) - h, len(Ya))]))
                Xa, Ya = Xa[keep], Ya[keep]
            gp = GP()
            gp.fit(Xa / cfg["box"], Ya)
            C = np.vstack([rng.uniform(lo, hi, (cfg["n_cand"], d)),
                           Xa[int(np.argmax(Ya))] + rng.normal(0, 0.1 * cfg["box"], (cfg["n_cand"], d))])
            C = np.clip(C, lo, hi)
            m, s = gp.predict(C / cfg["box"])
            th = C[int(np.argmax(expected_improvement(m, s, Ya.max())))]
        # [PC:evaluate] run one episode with θ, add (θ, R) to the data
        R, n, term, r = rollout(env, th, min(budget, total_steps - step))
        step += n
        if len(X) < cfg["max_evals"]:
            X.append(th), Y.append(R)
        rec.episode(step, R, n, is_success(term, r))
        mu = best_theta = np.asarray(X)[int(np.argmax(Y))]
        info = f"best={max(Y):.1f} n={len(X)}"
#@else
        # [PC:sample] sample θ_i ~ N(μ, Σ), run one episode each → returns R_i
        TH, R = [], []
        for _ in range(cfg["n_samples"]):
            if step >= total_steps:
                break
            th = rng.multivariate_normal(mu, cov)
            Ri, n, term, r = rollout(env, th, min(budget, total_steps - step))
            step += n
            TH.append(th), R.append(Ri)
        if len(R) < 2:
            break
        TH, R = np.asarray(TH), np.asarray(R)
#@if mode == "reps"
        # [PC:weights] REPS weights w_i ∝ exp(R_i / η), η from the dual under KL(p_new || p_old) ≤ ε
        w, eta = reps_weights(R, cfg["epsilon"])
        # [PC:update] weighted maximum likelihood: μ, Σ ← weighted mean and covariance of θ_i
        mu = w @ TH
        diff = TH - mu
        cov = (w[:, None] * diff).T @ diff + cfg["min_var"] * np.eye(d)
        info = f"eta={eta:.3g}"
#@elif mode == "power"
        # [PC:memory] keep the best rollouts so far (importance sampling over past θ)
        memory += list(zip(TH, R))
        memory = sorted(memory, key=lambda x: -x[1])[:cfg["n_best"]]
        # [PC:update] μ ← μ + Σ (θ_i − μ) Q_i / Σ Q_i   (Q_i = transformed return, positive)
        Rb = np.array([x[1] for x in memory])
        Q = np.exp(cfg["beta"] * (Rb - Rb.max()) / (Rb.std() + 1e-8))
        mu = mu + sum((th - mu) * q for (th, _), q in zip(memory, Q)) / Q.sum()
        # [PC:explore] exploration variance decays
        sigma = np.maximum(sigma * cfg["decay"], cfg["sigma_min"])
        cov = np.diag(sigma ** 2)
        info = f"sigma={sigma.mean():.3f}"
#@else
        # [PC:weights] PI² probabilities P_i = exp(−h (S_i − min S)/(max S − min S)),  cost S_i = −R_i
        S = -R
        P = np.exp(-cfg["h"] * (S - S.min()) / (S.max() - S.min() + 1e-12))
        P = P / P.sum()
        # [PC:update] μ ← Σ P_i θ_i;  covariance adaptation (PI²-CMA): Σ ← Σ P_i (θ_i − μ_old)(θ_i − μ_old)ᵀ
        diff = TH - mu
        mu = P @ TH
        cov = (1 - cfg["cov_lr"]) * cov + cfg["cov_lr"] * ((P[:, None] * diff).T @ diff) + cfg["min_var"] * np.eye(d)
        info = f"h={cfg['h']}"
#@endif
        # [PC:evaluate] evaluation episode with the mean θ = μ (recorded)
        if step < total_steps:
            Re, n, term, r = rollout(env, mu, min(budget, total_steps - step))
            step += n
            rec.episode(step, Re, n, is_success(term, r))
        else:
            Re = float("nan")
        info += f" eval={Re:.1f} samples_mean={R.mean():.1f}"
#@endif
        if it % cfg["log_every"] == 0 or step >= total_steps:
            print(f"[{name}] iter {it} step={step} {info} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()
'''
