# -*- coding: utf-8 -*-
# WG-RL-13 rl37: 오프라인 → 온라인 의사코드 (J13 RLPD, J14 Cal-QL, J15 HIL-SERL). 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

_DATA = P("data", 0, "Offline dataset D (random / rule / noisy-rule episodes, 1/3 each)")
_INPUT = R("input", 0, "Input  : actor π_θ (tanh-Gaussian), critic ensemble Q_1 … Q_E with LayerNorm, target critics, temperature α")
_PARAMS = R("params", 0, "Parameters : ensemble E, target subset size, update-to-data ratio G, batch |B| (half from D, half online), τ, γ")
_LOOP = P("loop", 0, "for each online environment step do")
_ACT = P("act", 1, "a ~ π_θ(· | s); store (s, a, r, s') in the online buffer")
_UPDATE = R("update", 1, "G times: y = r + γ (min over a random subset of target critics − α log π);  critics on a symmetric batch;  "
            "then one actor and α update")

RLPD = [_DATA, _INPUT, _PARAMS, _LOOP, _ACT, _UPDATE, P("end", 0, "end for")]

CALQL = [_DATA, _INPUT, R("params", 0, "Parameters : as RLPD + CQL weight α_CQL, sampled actions k, offline pre-training steps"),
         R("pretrain", 0, "Offline pre-training on D: TD loss + α_CQL (log Σ exp Q(s, ·) over π and uniform actions − Q(s, a)),  "
           "with Q(s, a_π) replaced by max(Q(s, a_π), V_μ(s))  (V_μ = discounted return-to-go in D)"),
         _LOOP, _ACT, R("update", 1, "Online fine-tuning: G critic updates per step on symmetric batches (D + online), then actor and α"),
         P("end", 0, "end for")]

HILSERL = [R("data", 0, "Demonstrations D = rule-policy episodes (simulated human demos)"), _INPUT, _PARAMS, _LOOP,
           R("intervene", 1, "Simulated intervention: with probability p_t (decaying to 0) the rule policy acts; the transition also goes to D"),
           P("act", 1, "otherwise a ~ π_θ(· | s); store (s, a, r, s') in the online buffer"),
           _UPDATE, P("end", 0, "end for")]


def catalog():
    return {
        "RLPD": (RLPD, "SAC", "오프라인 자료 절반 + 온라인 절반 대칭 표본, LayerNorm critic 앙상블, 높은 UTD"),
        "Cal-QL": (CALQL, "CQL", "CQL 하한을 데이터 return-to-go로 보정한 오프라인 사전 학습 → 온라인 미세 조정"),
        "HIL-SERL": (HILSERL, "RLPD", "시연 + 모의 사람 개입(규칙 정책)을 시연 버퍼에 넣는 RLPD"),
    }
