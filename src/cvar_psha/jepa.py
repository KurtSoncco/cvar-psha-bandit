"""Lightweight numpy Joint-Embedding Predictive Architecture (JEPA).

A small, from-scratch (no autograd, no new dependency) analog of
self-supervised joint-embedding predictive learning (LeCun; BYOL/I-JEPA
family): rather than regressing raw noisy rollout outcomes directly, two
encoders map (a) the epistemic parameter theta ("context") and (b) an
empirical, rollout-derived outcome summary ("target") into a shared latent
space, and a predictor learns to predict one embedding from the other. The
target branch is only ever updated as an exponential moving average (EMA)
of a separately-trained online copy, with gradients stopped through the EMA
path -- the standard BYOL/I-JEPA anti-collapse mechanism -- reinforced here
with an explicit per-dimension variance regularizer (VICReg-style) since
this small numpy model has no batch norm to lean on.

Both directions are trained (context->target and target->context), so both
online encoders receive gradient signal; only the EMA copies are frozen.

Nothing here ever sees the closed-form disaggregation formulas in
`disaggregation.py` -- the target view is built purely from realized
rollout quantities (`build_target_features`), matching the "scalar reward
only" constraint used throughout this project. The resulting context
embedding z_c(theta) is what `jepa_cvar.py` conditions its hierarchical
sampling policy on.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def _init_linear(rng: np.random.Generator, d_in: int, d_out: int, scale: float = 0.3):
    w = rng.normal(0.0, scale / np.sqrt(d_in), size=(d_in, d_out))
    b = np.zeros(d_out)
    return w, b


@dataclass
class _Linear:
    w: np.ndarray
    b: np.ndarray

    def copy(self) -> "_Linear":
        return _Linear(self.w.copy(), self.b.copy())


def build_target_features(y: float, reward: float, iw: float) -> np.ndarray:
    """Purely empirical, rollout-derived outcome summary -- no closed-form
    hazard/disaggregation formula involved. 3-D: [scaled reward, scaled
    log ground motion, scaled log importance weight]."""
    return np.array(
        [
            np.tanh(reward),
            np.tanh(0.3 * np.log1p(max(y, 0.0))),
            np.tanh(0.3 * np.log(max(iw, 1e-8))),
        ],
        dtype=float,
    )


class LightweightJEPA:
    """theta_dim -> embed_dim context encoder, feat_dim -> embed_dim target
    encoder, linear cross-predictors, EMA target copies, trained via
    hand-derived gradients (linear + tanh only, so backprop is closed-form).
    """

    def __init__(
        self,
        theta_dim: int = 2,
        feat_dim: int = 3,
        embed_dim: int = 4,
        ema_tau: float = 0.98,
        var_weight: float = 1.0,
        var_target: float = 0.5,
        lr: float = 0.05,
        seed: int = 0,
        use_replay: bool = False,
        replay_capacity: int = 64,
    ):
        rng = np.random.default_rng(seed)
        self._rng = rng
        self.embed_dim = embed_dim
        self.ema_tau = ema_tau
        self.var_weight = var_weight
        self.var_target = var_target
        self.lr = lr
        self.use_replay = bool(use_replay)
        self._replay: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=max(int(replay_capacity), 16))

        self.ctx = _Linear(*_init_linear(rng, theta_dim, embed_dim))
        self.tgt = _Linear(*_init_linear(rng, feat_dim, embed_dim))
        self.pred_c2t = _Linear(*_init_linear(rng, embed_dim, embed_dim))
        self.pred_t2c = _Linear(*_init_linear(rng, embed_dim, embed_dim))

        self.ctx_ema = self.ctx.copy()
        self.tgt_ema = self.tgt.copy()

    # --- forward passes -------------------------------------------------
    def encode_context(self, theta: np.ndarray, use_ema: bool = False) -> np.ndarray:
        theta = np.atleast_2d(theta)
        layer = self.ctx_ema if use_ema else self.ctx
        return np.tanh(theta @ layer.w + layer.b)

    def encode_target(self, feat: np.ndarray, use_ema: bool = False) -> np.ndarray:
        feat = np.atleast_2d(feat)
        layer = self.tgt_ema if use_ema else self.tgt
        return np.tanh(feat @ layer.w + layer.b)

    # --- training ---------------------------------------------------------
    def train_step(self, theta_batch: np.ndarray, feat_batch: np.ndarray) -> dict[str, float]:
        theta_in = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        feat_in = np.atleast_2d(np.asarray(feat_batch, dtype=np.float64))
        if self.use_replay:
            for r_i in range(theta_in.shape[0]):
                self._replay.append((theta_in[r_i].copy(), feat_in[r_i].copy()))
            theta_batch = np.vstack([p[0] for p in self._replay])
            feat_batch = np.vstack([p[1] for p in self._replay])
            if theta_batch.shape[0] < 16:
                n_pad = 16 - theta_batch.shape[0]
                idx_p = np.arange(n_pad) % theta_batch.shape[0]
                th_jit = theta_batch[idx_p] + self._rng.normal(0.0, 0.04, size=(n_pad, theta_batch.shape[1]))
                ft_jit = np.clip(feat_batch[idx_p] + self._rng.normal(0.0, 0.03, size=(n_pad, feat_batch.shape[1])), -0.999, 0.999)
                theta_batch = np.vstack([theta_batch, th_jit])
                feat_batch = np.vstack([feat_batch, ft_jit])
        else:
            theta_batch = theta_in
            feat_batch = feat_in
        n = theta_batch.shape[0]

        # Forward (online).
        pre_c = theta_batch @ self.ctx.w + self.ctx.b
        zc = np.tanh(pre_c)
        pre_t = feat_batch @ self.tgt.w + self.tgt.b
        zt = np.tanh(pre_t)

        pred_t = zc @ self.pred_c2t.w + self.pred_c2t.b  # predicts zt_ema
        pred_c = zt @ self.pred_t2c.w + self.pred_t2c.b  # predicts zc_ema

        # Forward (EMA, frozen / stop-gradient targets).
        zt_ema = self.encode_target(feat_batch, use_ema=True)
        zc_ema = self.encode_context(theta_batch, use_ema=True)

        err_t = pred_t - zt_ema  # (n, d)
        err_c = pred_c - zc_ema
        loss_pred = float(np.mean(np.sum(err_t**2, axis=1)) + np.mean(np.sum(err_c**2, axis=1)))

        # VICReg-style variance regularizer on the online embeddings, to
        # keep the online branches (and hence their EMA copies) from
        # collapsing to a constant.
        std_zc = np.sqrt(np.var(zc, axis=0) + 1e-8)
        std_zt = np.sqrt(np.var(zt, axis=0) + 1e-8)
        hinge_c = np.maximum(0.0, self.var_target - std_zc)
        hinge_t = np.maximum(0.0, self.var_target - std_zt)
        loss_var = float(np.sum(hinge_c) + np.sum(hinge_t))

        # --- gradients (hand-derived, linear+tanh only) ---
        d_pred_t = (2.0 / n) * err_t  # dL/d(pred_t)
        d_pred_c = (2.0 / n) * err_c

        g_pred_c2t_w = zc.T @ d_pred_t
        g_pred_c2t_b = d_pred_t.sum(axis=0)
        g_pred_t2c_w = zt.T @ d_pred_c
        g_pred_t2c_b = d_pred_c.sum(axis=0)

        d_zc_from_pred = d_pred_t @ self.pred_c2t.w.T  # (n,d)
        d_zt_from_pred = d_pred_c @ self.pred_t2c.w.T

        # Variance-hinge gradient: d/dzc[i,k] of -std_k when std_k < target.
        def _var_grad(z: np.ndarray, std: np.ndarray, hinge: np.ndarray) -> np.ndarray:
            active = (hinge > 0).astype(float)  # (d,)
            mean_z = z.mean(axis=0, keepdims=True)
            centered = z - mean_z
            # d(std_k)/d(z_ik) = centered_ik / (n * std_k)
            dstd = centered / (n * np.clip(std, 1e-6, None))[None, :]
            return -self.var_weight * active[None, :] * dstd

        d_zc = d_zc_from_pred + _var_grad(zc, std_zc, hinge_c)
        d_zt = d_zt_from_pred + _var_grad(zt, std_zt, hinge_t)

        d_pre_c = d_zc * (1.0 - zc**2)
        d_pre_t = d_zt * (1.0 - zt**2)

        g_ctx_w = theta_batch.T @ d_pre_c
        g_ctx_b = d_pre_c.sum(axis=0)
        g_tgt_w = feat_batch.T @ d_pre_t
        g_tgt_b = d_pre_t.sum(axis=0)

        # --- SGD update (online branches only) ---
        lr = self.lr
        self.pred_c2t.w -= lr * g_pred_c2t_w
        self.pred_c2t.b -= lr * g_pred_c2t_b
        self.pred_t2c.w -= lr * g_pred_t2c_w
        self.pred_t2c.b -= lr * g_pred_t2c_b
        self.ctx.w -= lr * g_ctx_w
        self.ctx.b -= lr * g_ctx_b
        self.tgt.w -= lr * g_tgt_w
        self.tgt.b -= lr * g_tgt_b

        # --- EMA update of target copies ---
        tau = self.ema_tau
        self.ctx_ema.w = tau * self.ctx_ema.w + (1 - tau) * self.ctx.w
        self.ctx_ema.b = tau * self.ctx_ema.b + (1 - tau) * self.ctx.b
        self.tgt_ema.w = tau * self.tgt_ema.w + (1 - tau) * self.tgt.w
        self.tgt_ema.b = tau * self.tgt_ema.b + (1 - tau) * self.tgt.b

        return {"loss_pred": loss_pred, "loss_var": loss_var}

    # --- gradient utility for downstream policy use ------------------------
    def context_jacobian(self, theta: np.ndarray) -> np.ndarray:
        """d z_c / d theta at a single point theta (d_embed, d_theta), for
        policies that want to move theta along a latent direction."""
        theta = np.atleast_2d(theta)
        pre = theta @ self.ctx.w + self.ctx.b
        z = np.tanh(pre)
        # dz/dtheta = diag(1-z^2) @ W^T
        return ((1.0 - z**2).T) * self.ctx.w.T  # (embed_dim, theta_dim), single-row theta


class ActionConditionedLightweightJEPA:
    """Agentic-JEPA action-conditioned latent world model (zero autograd dependency).

    Maps ``(context_state theta, proposal_action a)`` -> predicted EMA target outcome
    embedding ``z_t_ema`` alongside an inverse-assisted context recovery path
    ``(z_t, a) -> z_c_ema``, stabilized by EMA target encoders and VICReg per-dimension
    variance regularization. Maintains a running EMA goal embedding ``z_goal`` of
    high-efficiency tail outcomes so candidate actions can be scored in latent space
    prior to expensive solver queries.
    """

    def __init__(
        self,
        theta_dim: int = 7,
        action_dim: int = 3,
        feat_dim: int = 3,
        embed_dim: int = 6,
        ema_tau: float = 0.97,
        var_weight: float = 1.0,
        var_target: float = 0.45,
        lr: float = 0.045,
        seed: int = 0,
        use_replay: bool = False,
        replay_capacity: int = 96,
    ):
        rng = np.random.default_rng(seed)
        self._rng = rng
        self.theta_dim = theta_dim
        self.action_dim = action_dim
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.ema_tau = ema_tau
        self.var_weight = var_weight
        self.var_target = var_target
        self.lr = lr
        self.use_replay = bool(use_replay)
        self._replay: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = deque(
            maxlen=max(int(replay_capacity), 16)
        )

        self.ctx = _Linear(*_init_linear(rng, theta_dim, embed_dim))
        self.act = _Linear(*_init_linear(rng, action_dim, embed_dim))
        self.tgt = _Linear(*_init_linear(rng, feat_dim, embed_dim))

        # Action-conditioned forward predictor: [z_c, e_a] -> z_t_ema
        self.pred_z = _Linear(*_init_linear(rng, embed_dim, embed_dim))
        self.pred_a = _Linear(*_init_linear(rng, embed_dim, embed_dim))
        # Action-conditioned inverse/context consistency: [z_t, e_a] -> z_c_ema
        self.inv_t = _Linear(*_init_linear(rng, embed_dim, embed_dim))
        self.inv_a = _Linear(*_init_linear(rng, embed_dim, embed_dim))

        self.ctx_ema = self.ctx.copy()
        self.tgt_ema = self.tgt.copy()
        self.z_goal = np.zeros(embed_dim, dtype=np.float64)
        self.has_goal = False

    def encode_context(self, theta: np.ndarray, use_ema: bool = False) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        layer = self.ctx_ema if use_ema else self.ctx
        return np.tanh(theta @ layer.w + layer.b)

    def encode_action(self, action: np.ndarray) -> np.ndarray:
        action = np.atleast_2d(np.asarray(action, dtype=np.float64))
        return np.tanh(action @ self.act.w + self.act.b)

    def encode_target(self, feat: np.ndarray, use_ema: bool = False) -> np.ndarray:
        feat = np.atleast_2d(np.asarray(feat, dtype=np.float64))
        layer = self.tgt_ema if use_ema else self.tgt
        return np.tanh(feat @ layer.w + layer.b)

    def predict_outcome_latent(self, theta: np.ndarray, action: np.ndarray) -> np.ndarray:
        zc = self.encode_context(theta, use_ema=False)
        ea = self.encode_action(action)
        if zc.shape[0] == 1 and ea.shape[0] > 1:
            zc = np.repeat(zc, ea.shape[0], axis=0)
        elif ea.shape[0] == 1 and zc.shape[0] > 1:
            ea = np.repeat(ea, zc.shape[0], axis=0)
        return (zc @ self.pred_z.w + self.pred_z.b) + (ea @ self.pred_a.w + self.pred_a.b)

    def train_step(
        self,
        theta_batch: np.ndarray,
        action_batch: np.ndarray,
        feat_batch: np.ndarray,
        goal_weights: np.ndarray | None = None,
    ) -> dict[str, float]:
        theta_in = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        act_in = np.atleast_2d(np.asarray(action_batch, dtype=np.float64))
        feat_in = np.atleast_2d(np.asarray(feat_batch, dtype=np.float64))
        gw_in = (
            np.zeros(theta_in.shape[0], dtype=np.float64)
            if goal_weights is None
            else np.maximum(np.asarray(goal_weights, dtype=np.float64).ravel(), 0.0)
        )
        if self.use_replay:
            for r_i in range(theta_in.shape[0]):
                self._replay.append(
                    (
                        theta_in[r_i].copy(),
                        act_in[r_i].copy(),
                        feat_in[r_i].copy(),
                        float(gw_in[r_i]) if r_i < gw_in.size else 0.0,
                    )
                )
            theta_b = np.vstack([p[0] for p in self._replay])
            act_b = np.vstack([p[1] for p in self._replay])
            feat_b = np.vstack([p[2] for p in self._replay])
            gw_all = np.array([p[3] for p in self._replay], dtype=np.float64)
            if theta_b.shape[0] < 16:
                n_pad = 16 - theta_b.shape[0]
                idx_p = np.arange(n_pad) % theta_b.shape[0]
                theta_b = np.vstack([theta_b, theta_b[idx_p] + self._rng.normal(0.0, 0.035, size=(n_pad, theta_b.shape[1]))])
                act_b = np.vstack([act_b, act_b[idx_p] + self._rng.normal(0.0, 0.025, size=(n_pad, act_b.shape[1]))])
                feat_b = np.vstack([feat_b, np.clip(feat_b[idx_p] + self._rng.normal(0.0, 0.03, size=(n_pad, feat_b.shape[1])), -0.999, 0.999)])
                gw_all = np.concatenate([gw_all, np.zeros(n_pad, dtype=np.float64)])
            goal_weights = gw_all if float(gw_all.sum()) > 1e-12 else None
        else:
            theta_b = theta_in
            act_b = act_in
            feat_b = feat_in
        n = theta_b.shape[0]

        zc = np.tanh(theta_b @ self.ctx.w + self.ctx.b)
        ea = np.tanh(act_b @ self.act.w + self.act.b)
        zt = np.tanh(feat_b @ self.tgt.w + self.tgt.b)

        pred_t = (zc @ self.pred_z.w + self.pred_z.b) + (ea @ self.pred_a.w + self.pred_a.b)
        pred_c = (zt @ self.inv_t.w + self.inv_t.b) + (ea @ self.inv_a.w + self.inv_a.b)

        zt_ema = self.encode_target(feat_b, use_ema=True)
        zc_ema = self.encode_context(theta_b, use_ema=True)

        err_t = pred_t - zt_ema
        err_c = pred_c - zc_ema
        loss_pred = float(np.mean(np.sum(err_t ** 2, axis=1)) + 0.5 * np.mean(np.sum(err_c ** 2, axis=1)))

        if n >= 2:
            std_zc = np.sqrt(np.var(zc, axis=0) + 1e-8)
            std_zt = np.sqrt(np.var(zt, axis=0) + 1e-8)
            hinge_c = np.maximum(0.0, self.var_target - std_zc)
            hinge_t = np.maximum(0.0, self.var_target - std_zt)
        else:
            std_zc = np.ones(self.embed_dim)
            std_zt = np.ones(self.embed_dim)
            hinge_c = np.zeros(self.embed_dim)
            hinge_t = np.zeros(self.embed_dim)
        loss_var = float(np.sum(hinge_c) + np.sum(hinge_t))

        d_pred_t = (2.0 / n) * err_t
        d_pred_c = (1.0 / n) * err_c

        g_pz_w = zc.T @ d_pred_t
        g_pz_b = d_pred_t.sum(axis=0)
        g_pa_w = ea.T @ d_pred_t
        g_pa_b = d_pred_t.sum(axis=0)

        g_it_w = zt.T @ d_pred_c
        g_it_b = d_pred_c.sum(axis=0)
        g_ia_w = ea.T @ d_pred_c
        g_ia_b = d_pred_c.sum(axis=0)

        def _var_grad(z: np.ndarray, std: np.ndarray, hinge: np.ndarray) -> np.ndarray:
            if n < 2:
                return np.zeros_like(z)
            active = (hinge > 0).astype(float)
            centered = z - z.mean(axis=0, keepdims=True)
            dstd = centered / (n * np.clip(std, 1e-6, None))[None, :]
            return -self.var_weight * active[None, :] * dstd

        d_zc = d_pred_t @ self.pred_z.w.T + _var_grad(zc, std_zc, hinge_c)
        d_zt = d_pred_c @ self.inv_t.w.T + _var_grad(zt, std_zt, hinge_t)
        d_ea = d_pred_t @ self.pred_a.w.T + d_pred_c @ self.inv_a.w.T

        d_pre_c = np.clip(d_zc * (1.0 - zc ** 2), -2.0, 2.0)
        d_pre_t = np.clip(d_zt * (1.0 - zt ** 2), -2.0, 2.0)
        d_pre_a = np.clip(d_ea * (1.0 - ea ** 2), -2.0, 2.0)

        lr = self.lr
        self.pred_z.w -= lr * np.clip(g_pz_w, -2.0, 2.0)
        self.pred_z.b -= lr * np.clip(g_pz_b, -2.0, 2.0)
        self.pred_a.w -= lr * np.clip(g_pa_w, -2.0, 2.0)
        self.pred_a.b -= lr * np.clip(g_pa_b, -2.0, 2.0)
        self.inv_t.w -= lr * np.clip(g_it_w, -2.0, 2.0)
        self.inv_t.b -= lr * np.clip(g_it_b, -2.0, 2.0)
        self.inv_a.w -= lr * np.clip(g_ia_w, -2.0, 2.0)
        self.inv_a.b -= lr * np.clip(g_ia_b, -2.0, 2.0)

        self.ctx.w -= lr * np.clip(theta_b.T @ d_pre_c, -2.0, 2.0)
        self.ctx.b -= lr * np.clip(d_pre_c.sum(axis=0), -2.0, 2.0)
        self.tgt.w -= lr * np.clip(feat_b.T @ d_pre_t, -2.0, 2.0)
        self.tgt.b -= lr * np.clip(d_pre_t.sum(axis=0), -2.0, 2.0)
        self.act.w -= lr * np.clip(act_b.T @ d_pre_a, -2.0, 2.0)
        self.act.b -= lr * np.clip(d_pre_a.sum(axis=0), -2.0, 2.0)

        tau = self.ema_tau
        self.ctx_ema.w = tau * self.ctx_ema.w + (1.0 - tau) * self.ctx.w
        self.ctx_ema.b = tau * self.ctx_ema.b + (1.0 - tau) * self.ctx.b
        self.tgt_ema.w = tau * self.tgt_ema.w + (1.0 - tau) * self.tgt.w
        self.tgt_ema.b = tau * self.tgt_ema.b + (1.0 - tau) * self.tgt.b

        if goal_weights is not None:
            gw = np.maximum(np.asarray(goal_weights, dtype=np.float64).ravel(), 0.0)
            gw_sum = float(gw.sum())
            if gw_sum > 1e-12:
                batch_goal = (gw[:, None] * zt_ema).sum(axis=0) / gw_sum
                if not self.has_goal:
                    self.z_goal = batch_goal.copy()
                    self.has_goal = True
                else:
                    self.z_goal = 0.70 * self.z_goal + 0.30 * batch_goal

        return {"loss_pred": loss_pred, "loss_var": loss_var}

    def score_candidate_actions(
        self,
        theta_ctx: np.ndarray,
        candidate_actions: np.ndarray,
        z_goal: np.ndarray | None = None,
        anchor_action: np.ndarray | None = None,
        trust_l2: float = 0.08,
    ) -> np.ndarray:
        """Score candidate actions in latent space by cosine alignment to ``z_goal`` minus trust-region penalty."""
        cands = np.atleast_2d(np.asarray(candidate_actions, dtype=np.float64))
        goal = self.z_goal if z_goal is None else np.asarray(z_goal, dtype=np.float64).ravel()
        g_norm = float(np.linalg.norm(goal))
        if g_norm <= 1e-10:
            return np.zeros(cands.shape[0], dtype=np.float64)

        ctx_arr = np.atleast_2d(np.asarray(theta_ctx, dtype=np.float64))
        ctx_mean = ctx_arr.mean(axis=0, keepdims=True)
        z_pred = self.predict_outcome_latent(ctx_mean, cands)  # (K_cand, embed_dim)
        p_norm = np.maximum(np.linalg.norm(z_pred, axis=1), 1e-10)
        cos_sim = (z_pred @ goal) / (p_norm * g_norm)

        if anchor_action is not None and trust_l2 > 0.0:
            anc = np.asarray(anchor_action, dtype=np.float64).ravel()[None, :]
            pen = trust_l2 * np.sum((cands - anc) ** 2, axis=1)
            return cos_sim - pen
        return cos_sim
