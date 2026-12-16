#!/usr/bin/env python3
"""LaTeX equation registry (26 numbered display blocks) and 6 bespoke inline SVG technical drawings
for the 100% self-contained EQ-JEPA + SeisGNO Architecture & Statistical Explainer HTML.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Complete 26-Block Display LaTeX Registry (covering Claude §A-§F Checklist)
# ---------------------------------------------------------------------------
EQUATIONS: dict[str, tuple[str, str]] = {
    "eq1": (
        "(1)",
        r"\mathbb{P}\!\big(\mathcal{E}_{0:5}\big) \;=\; "
        r"\underbrace{p_{L0}(N,\mathbf{M}\mid\mathcal{H}_t)}_{\text{Two-Scale H-JEPA PP}} \;\cdot\; "
        r"\underbrace{p_{L1}(\mathbf{x},z\mid\mathbf{M},\mathcal{H}_t)}_{\text{Rotated-Fault Density}} \;\cdot\; "
        r"\underbrace{p_{L2}(\mathbf{Sa},a_g(\cdot)\mid\mathbf{M},\mathbf{x},z)}_{\text{Latent-Indexable GM}} \;\cdot\; "
        r"\underbrace{p_{L3}(Y,\mathbf{u}(\cdot)\mid a_g,\theta_a,\mathcal{G})}_{\text{SeisGNO + NLTHA}} "
        r"\qquad \text{with } \frac{\partial \lambda_{L0}}{\partial a_t} \equiv 0 \;\;(\mathbf{I1}).",
    ),
    "eq2": (
        "(2)",
        r"\begin{aligned}"
        r"\mathcal{L}_{\mathrm{JEPA}} &= \mathbb{E}\!\Big[\big\|P_\phi(z_t,\Delta t)-\mathrm{sg}(z^{\mathrm{EMA}}_{t+\Delta t})\big\|_2^2\Big] + \lambda_v \mathcal{L}_{\mathrm{VICReg}}(z_t) + \lambda_s \mathcal{L}_{\mathrm{SIGReg}}(z_t), \\[6pt]"
        r"\mathcal{L}_{\mathrm{SIGReg}}(Z) &= \frac{1}{K}\sum_{k=1}^{K}\int_{-T}^{T} \left|\frac{1}{B}\sum_{i=1}^{B} e^{i s \mathbf{u}_k^\top \tilde{z}_i} - e^{-s^2/2}\right|^2 e^{-s^2/2}\,\mathrm{d}s, \qquad "
        r"\mathrm{PR} = \frac{(\sum_j \lambda_j)^2}{\sum_j \lambda_j^2} \ge 8.0."
        r"\end{aligned}",
    ),
    "eq3": (
        "(3)",
        r"\begin{aligned}"
        r"\log j_N^{\mathrm{Pois}}(\{x_i\}_{i=1}^N) &= \sum_{i=1}^{N}\log\!\big(\Lambda_t f_t(x_i)\big) - \Lambda_t - \log(N!), \\[6pt]"
        r"\log j_N^{\mathrm{NB}}(\{x_i\}_{i=1}^N;\, r_t) &= \log\frac{\Gamma(N+r_t)}{\Gamma(r_t)\,N!} + r_t\log\!\frac{r_t}{r_t+\Lambda_t} + N\log\!\frac{\Lambda_t}{r_t+\Lambda_t} + \sum_{i=1}^{N}\log f_t(x_i) \;\xrightarrow{\,r_t\to\infty\,}\; \log j_N^{\mathrm{Pois}}, \\[6pt]"
        r"\widehat{\sum_{i=1}^N \log f_t(x_i)}^{\mathrm{HT}} &= \frac{N}{n_{\mathrm{sub}}}\sum_{i\in\mathcal{S}_{\mathrm{unif}}} \log f_t(x_i) \qquad (\text{A1--A2: unbiased Horvitz--Thompson subsample})."
        r"\end{aligned}",
    ),
    "eq4": (
        "(4)",
        r"\begin{aligned}"
        r"\Lambda(t,\Delta) &= \int_0^\Delta \lambda(t+\tau)\,\mathrm{d}\tau \;=\; \mu_{\mathrm{bg}}(z_{\mathrm{slow}})\,\Delta \;+\; c_{\mathrm{fast}}(z_{\mathrm{fast}})\,\mathrm{exc}_t\,\ln\!\left(1+\frac{\Delta}{\tau_0}\right), \\[6pt]"
        r"\Lambda_{\mathrm{bg}}(t,\Delta_1+\Delta_2) &= \Lambda_{\mathrm{bg}}(t,\Delta_1) + \Lambda_{\mathrm{bg}}(t+\Delta_1,\Delta_2) \quad\Longleftrightarrow\quad \frac{\partial c_{\mathrm{fast}}}{\partial \Delta} \equiv 0 \;\;(\mathbf{I2},\;\text{A5}), \\[6pt]"
        r"r(z_t) &= \mathrm{softplus}(\mathbf{w}_r^\top z_t^{\mathrm{OOF}} + b_r), \qquad u_i^{\mathrm{PIT}} = F_{\mathrm{NB}}(N_i-1;\Lambda_i,r_i) + U_i\big(F_{\mathrm{NB}}(N_i)-F_{\mathrm{NB}}(N_i-1)\big),\;\; U_i\sim\mathcal{U}(0,1)."
        r"\end{aligned}",
    ),
    "eq5": (
        "(5)",
        r"\begin{aligned}"
        r"\mathbb{E}[M_0] &= M_{0,\min}\frac{\beta}{1-e^{-\beta\Delta m}}\,\frac{e^{(\gamma-\beta)\Delta m}-1}{\gamma-\beta}, \qquad \gamma = 1.5\ln 10, \quad M_0(M)=10^{1.5M+9.1}\;\mathrm{N\cdot m}, \\[6pt]"
        r"\mathcal{L}_{\mathrm{Kostrov}} &= \mathrm{ReLU}\!\left(0.5 - \frac{\dot{M}_{0,\mathrm{bg}}}{\dot{M}_{0,\mathrm{tect}}}\right)^{\!2} + \mathrm{ReLU}\!\left(\frac{\dot{M}_{0,\mathrm{bg}}}{\dot{M}_{0,\mathrm{tect}}} - 1.6\right)^{\!2} \quad (\text{A4: background-only}), \\[6pt]"
        r"\Lambda_{\mathrm{eng}} &= \Lambda_{\mathrm{total}}\cdot p_{\mathrm{mag}}(M\ge M_{\mathrm{eng}})\cdot p_{\mathrm{spatial}}(R\le R_{\max}), \qquad p_{\mathrm{spatial}} = \sum_{k=1}^{K} \pi_k \iint_{R\le R_{\max}} f_k(\mathbf{x})\,\mathrm{d}\mathbf{x} \;\;(\text{A6: Gauss--Legendre})."
        r"\end{aligned}",
    ),
    "eq6": (
        "(6)",
        r"\begin{aligned}"
        r"\ln Sa(T_p) &= \mu_{\mathrm{GMM}}(M,R_{\mathrm{hyp}},V_{S30};T_p) + \sigma(T_p)\Big[\rho_p\,\varepsilon + \sqrt{1-\rho_p^2}\,\mathbf{b}_p^\top \mathbf{z}_{\mathrm{gm}}\Big], \qquad \varepsilon\sim\mathcal{N}(0,1),\;\mathbf{z}_{\mathrm{gm}}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_{10}), \\[6pt]"
        r"\mathrm{Var}\!\big(\ln Sa(T_p)\big) &= \sigma^2(T_p)\big[\rho_p^2 + (1-\rho_p^2)\|\mathbf{b}_p\|_2^2\big] = \sigma^2(T_p), \qquad \mathrm{Corr}\!\big(\ln Sa_p,\ln Sa_q\big) = \rho_p\rho_q + \sqrt{(1-\rho_p^2)(1-\rho_q^2)}\,\mathbf{b}_p^\top\mathbf{b}_q."
        r"\end{aligned}",
    ),
    "eq7": (
        "(7)",
        r"\begin{aligned}"
        r"H_{\mathrm{PSA}}(\omega;\omega_0,\zeta) &= \frac{-\omega_0^2}{\omega_0^2 - \omega^2 + 2i\zeta\omega_0\omega} \;\neq\; H_{\mathrm{abs}}(\omega) = \frac{\omega_0^2 + 2i\zeta\omega_0\omega}{\omega_0^2 - \omega^2 + 2i\zeta\omega_0\omega} \qquad (\text{A11: } O(2\zeta)\text{ exact GMM target}), \\[6pt]"
        r"\ln D_{5\text{--}95}(M,R,V_{S30}) &= \ln\!\big(D_{\mathrm{src}}(M) + D_{\mathrm{path}}(R)\big) + f_{\mathrm{site}}(V_{S30}) \qquad (\text{A12: Afshari--Stewart, } 3.1\,\mathrm{s}\text{ at }M5 \to 28.3\,\mathrm{s}\text{ at }M7.5)."
        r"\end{aligned}",
    ),
    "eq8": (
        "(8)",
        r"\begin{aligned}"
        r"\frac{p(\mathbf{u})}{q_{\boldsymbol{\delta}}(\mathbf{u})} &= \exp\!\left(-\boldsymbol{\delta}^\top\!\left(\mathbf{u}-\tfrac{1}{2}\boldsymbol{\delta}\right)\right), \qquad "
        r"w_{\mathrm{def}}(\mathbf{u}) = \frac{1}{(1-\varepsilon_{\mathrm{def}})\exp\!\big(\boldsymbol{\delta}^\top(\mathbf{u}-\tfrac{1}{2}\boldsymbol{\delta})\big) + \varepsilon_{\mathrm{def}}} \;\le\; \frac{1}{\varepsilon_{\mathrm{def}}}, \\[6pt]"
        r"\mathbb{E}_{q_{\mathrm{def}}}[w_{\mathrm{def}}] &= 1, \qquad \mathbb{E}_{q_{\mathrm{def}}}[w_{\mathrm{def}}\mathbf{u}] = \mathbf{0}, \qquad \mathbb{E}_{q_{\mathrm{def}}}[w_{\mathrm{def}}\mathbf{u}\mathbf{u}^\top] = \mathbf{I} \qquad (\text{G08 moment identity})."
        r"\end{aligned}",
    ),
    "eq9": (
        "(9)",
        r"\begin{aligned}"
        r"\mathbf{M}_L \ddot{\mathbf{u}} + \mathbf{C}_L \dot{\mathbf{u}} + \mathbf{f}_s(\mathbf{u},\mathbf{z}) - \mathbf{K}_G \mathbf{u} &= -\mathbf{M}_L\boldsymbol{\iota}\,a(t), \qquad "
        r"\mathbf{K}_L = \mathbf{K}_{rr} - \mathbf{K}_{rc}\mathbf{K}_{cc}^{-1}\mathbf{K}_{cr}, \\[6pt]"
        r"\mathbf{C}_L &= \alpha_R \mathbf{M}_L + \beta_R \mathbf{K}_L \;\;(\zeta=5\%\text{ at }\omega_1,\omega_3,\;\text{A18}), \qquad "
        r"K_{G,ss} = \frac{P_s}{h_s} + \frac{P_{s+1}}{h_{s+1}},\;\; K_{G,s,s\pm 1} = -\frac{P_{\max}}{h_{\max}}\;\;(\text{Amend. 3})."
        r"\end{aligned}",
    ),
    "eq10": (
        "(10)",
        r"\begin{aligned}"
        r"\mathbf{u}^{(1)} &= \frac{\boldsymbol{\phi}_1}{\omega_1^2}, \qquad "
        r"\lambda_y = \min_{e\in\mathcal{E}}\frac{M_{y,e}}{\|\mathbf{s}_e(\mathbf{u}^{(1)})\|_\infty}, \qquad "
        r"u_y = \frac{\lambda_y\,|\phi_{1,\mathrm{roof}}|}{\omega_1^2}, \qquad "
        r"\eta_{\mathrm{eff}} = \frac{\lambda_y}{|\Gamma_1|\,g}, \\[6pt]"
        r"\Pi_1 &= \frac{\mathrm{PGA}\cdot T_1^2}{u_y}, \qquad \Pi_2 = \frac{T_p}{T_1}, \qquad \Pi_3 = \xi_{\mathrm{eq}} = \zeta + \frac{1}{4\pi}\frac{\sum_e E_{D,e}(2\theta_{y,e})}{\sum_e E_{S0,e}(2\theta_{y,e})}."
        r"\end{aligned}",
    ),
    "eq11": (
        "(11)",
        r"\begin{aligned}"
        r"\mathbf{u}_{\mathrm{raw}}(t) &= \mathbf{u}_{\mathrm{lin}}(t) + \tanh\!\left(\frac{\|\mathbf{z}(t)\|_1}{z_{\mathrm{ref}}}\right)\mathbf{w}_\theta(t) \;\implies\; \mathbf{z}\equiv\mathbf{0} \;\Longrightarrow\; \mathbf{u}_{\mathrm{raw}}\equiv\mathbf{u}_{\mathrm{lin}}\text{ and }\mu_d = \frac{Sa(T_1)}{\eta_{\mathrm{eff}} g}\;\;(\mathbf{G16}), \\[6pt]"
        r"\big(\mathcal{K}_\theta\mathbf{v}\big)(t) &= \mathcal{F}^{-1}\!\left[\sum_{m=1}^{N_\varphi}\mathbf{P}_m\,\mathbf{R}_\theta\!\big(\boldsymbol{\psi}_m,\tfrac{\omega}{\omega_m}\big)\widehat{\mathbf{v}}_m(\omega) \;+\; \Big(\mathbf{I}-\sum_{m=1}^{N_\varphi}\mathbf{P}_m\Big)\mathbf{W}_{\mathrm{res}}(\omega)\widehat{\mathbf{v}}(\omega)\right]\!(t), \\[6pt]"
        r"\mathbf{P}_C &= \sum_{m\in C}\boldsymbol{\phi}_m\boldsymbol{\phi}_m^\top\mathbf{M}_L \;\;(\text{Prop. 1: }SO(d)\text{-invariant}), \qquad \sum_{b=1}^{4}\chi_b(\nu) + \chi_{\mathrm{id}}(\nu) \equiv 1 \;\;(\mathbf{G21})."
        r"\end{aligned}",
    ),
    "eq12": (
        "(12)",
        r"\begin{aligned}"
        r"g_e(Y;h) &= \sqrt{\hat{s}_e^2+\delta_0^2} - \sqrt{Y_{0,e}^2+\delta_0^2} + \mathbf{c}_e(h)^\top \mathbf{Y}_\beta, \qquad r_e = (g_e)^+, \qquad \mathbf{Y}_\beta = -\frac{\partial \mathcal{F}^h(\boldsymbol{\beta};h)}{\partial\boldsymbol{\beta}},\;\; (\mathcal{F}^h)'(\mathbf{0})=\mathbf{0}, \\[6pt]"
        r"\Phi^*(Y;h) &= \tilde{\Phi}^*\!\big(\mathbf{r}(Y;h);h\big) = \tilde{f}(\mathbf{r};h) - \tilde{f}(\mathbf{0};h) - \nabla_{\mathbf{r}}\tilde{f}(\mathbf{0};h)^\top\mathbf{r}, \qquad \frac{\partial^2 \tilde{f}}{\partial r_e\partial r_f} \ge 0 \;\implies\; \nabla_{\mathbf{r}}\tilde{\Phi}^*(\mathbf{r}) \ge \mathbf{0}\text{ on }\mathbb{R}_{\ge 0}^M."
        r"\end{aligned}",
    ),
    "eq13": (
        "(13)",
        r"\begin{aligned}"
        r"\dot{\kappa}^p_e &= \lambda_e\,\frac{\hat{s}_e}{\sqrt{\hat{s}_e^2+\delta_0^2}}, \qquad \dot{\boldsymbol{\beta}} = \sum_{e}\lambda_e\,\mathbf{c}_e \ge \mathbf{0}, \qquad \lambda_e := \frac{\partial \tilde{\Phi}^*}{\partial r_e} \ge 0, \\[6pt]"
        r"\mathcal{D} &= Y^\top\nabla_Y\Phi^*(Y) \;\ge\; \Phi^*(Y) - \Phi^*(0) - \nabla\Phi^*(0)^\top Y = \Phi^*(Y) \;\ge\; 0 \quad (\text{sign-of-}Y_\beta\text{-agnostic!}), \\[6pt]"
        r"\mathcal{D} &= \sum_{e\text{ active}}\lambda_e\,\Big(\hat{s}_e\phi_e'(\hat{s}_e) + \mathbf{c}_e^\top\mathbf{Y}_\beta\Big) \;\ge\; \sum_{e\text{ active}}\lambda_e\,(Y_{0,e} + r_e) \;\ge\; 0 \qquad (\mathbf{G17},\;\text{exact for softening \& hardening})."
        r"\end{aligned}",
    ),
    "eq14": (
        "(14)",
        r"\begin{aligned}"
        r"g(t) &= E_I(t) - E_K(t) - E_S(t) - E_D(t) - E_H(t) - E_G(t) = 0, \qquad E_G(t) = -\tfrac{1}{2}\mathbf{u}(t)^\top\mathbf{K}_G\mathbf{u}(t) \;\;(\text{Amend. 4}), \\[6pt]"
        r"g_k(\Delta\mathbf{u}_k + \tau\mathbf{d}_k) &= g_k^- + b_k\tau - c_{2,k}\tau^2, \qquad \mathbf{d}_k = \nabla_{\Delta\mathbf{u}_k}g_k^-, \qquad \tau^* = \frac{-2g_k^-}{b_k + \sqrt{b_k^2 + 4c_{2,k}g_k^-}} \;\;\text{(Citardauq exact root)}, \\[6pt]"
        r"\rho_k &= \frac{|g_k^+|}{|g_k^-|} < 1 \;\;(\mathbf{G18}), \qquad \mathbf{f}_s(\mathbf{u}_{\mathrm{res}},\mathbf{z}_{\mathrm{end}}) - \mathbf{K}_G\mathbf{u}_{\mathrm{res}} = \mathbf{0} \;\;(\text{exact residual drift}), \qquad \lambda_{\min}\!\Big(\tfrac{\partial\mathbf{f}_s}{\partial\mathbf{u}}-\mathbf{K}_G\Big)<0\implies\text{collapse}."
        r"\end{aligned}",
    ),
    "eq15": (
        "(15)",
        r"\begin{aligned}"
        r"\eta &= \gamma_1 r_{\mathrm{norm}}^{\mathrm{raw}} + \gamma_2 g_{\mathrm{norm}}^{\mathrm{raw}} + \gamma_3 d_M, \qquad d_M = \frac{\sqrt{(\boldsymbol{\psi}-\bar{\boldsymbol{\psi}})^\top\boldsymbol{\Sigma}_\psi^{-1}(\boldsymbol{\psi}-\bar{\boldsymbol{\psi}})}}{d_{M,99}}, \\[6pt]"
        r"\hat{Q}_{1-\alpha}(\eta) &= c_{\mathrm{conf}}\cdot \hat{q}_{1-\alpha}^{\mathrm{PWL},8}(\eta), \qquad \mathbb{P}\!\Big(e_{\mathrm{RRMSE}} \le \hat{Q}_{1-\alpha}(\eta)\Big) \ge 1 - \alpha \;\;(\text{split-conformal, }\mathbf{G20}), \\[6pt]"
        r"\text{Tier-A deterministic fallback:} &\quad \xi_i^{\mathrm{det}} = \mathbf{1}\!\big\{\hat{Q}_{1-\alpha}(\eta_i) > e_{\mathrm{tol}} \;\lor\; d_{M,i} > 2.5\big\}."
        r"\end{aligned}",
    ),
    "eq16": (
        "(16)",
        r"\begin{aligned}"
        r"P_{\mathrm{coll}}(\mu_d;\mu_{\mathrm{coll}}) &= \Phi\!\left(\frac{\ln(\mu_d/\mu_{\mathrm{coll}})}{\beta_{\mathrm{coll}}}\right) \xrightarrow{\,\mu_d\to 0\,} 0 \qquad (\text{A17: monotone lognormal fragility}), \\[6pt]"
        r"Y &= (1 - P_{\mathrm{coll}})\,\mathrm{clip}\!\Big(L_{\mathrm{NS}}(\mathrm{PFA}) + L_{\mathrm{S}}(\mathrm{IDR}) + L_{\mathrm{demo}}(\mathrm{RIDR}),\,0,\,0.95\Big) + P_{\mathrm{coll}}\cdot 1.0 \qquad (\text{A20: smooth mixture})."
        r"\end{aligned}",
    ),
    "eq17": (
        "(17)",
        r"\begin{aligned}"
        r"\mathrm{CVaR}_\alpha(Y) &= \min_{v\in\mathbb{R}}\!\left\{v + \frac{1}{1-\alpha}\,\mathbb{E}\!\big[(Y-v)^+\big]\right\}, \qquad \frac{\partial}{\partial v}\!\left.\left[v + \frac{\mathbb{E}(Y-v)^+}{1-\alpha}\right]\right|_{v=\mathrm{VaR}_\alpha} = 0, \\[6pt]"
        r"S_{\mathrm{FZ}}(v,c;y) &= -\frac{1}{1-\alpha}\!\Big(\mathbf{1}\{y>v\}(y-v) + (1-\alpha)(v-c)\Big)e^{-c} - e^{-c} + 1 \qquad (\mathcal{G}_2(c)=1-e^{-c}\text{ concave!}), \\[6pt]"
        r"\frac{\partial \mathbb{E}[S_{\mathrm{FZ}}]}{\partial v} &= \frac{e^{-c}}{1-\alpha}\big(F_Y(v)-\alpha\big)=0 \;\iff\; v=\mathrm{VaR}_\alpha, \qquad \frac{\partial \mathbb{E}[S_{\mathrm{FZ}}]}{\partial c} = e^{-c}\big(c - \mathrm{CVaR}_\alpha\big)=0 \;\iff\; c=\mathrm{CVaR}_\alpha."
        r"\end{aligned}",
    ),
    "eq18": (
        "(18)",
        r"\begin{aligned}"
        r"\hat{c}_{\mathrm{MFIS}} &= \hat{v} + \frac{1}{(1-\alpha)\sum_i w_i}\sum_{i=1}^{N} w_i\!\left[g_{\mathrm{LF},i} + \frac{\xi_i}{p_i}\big(g_{\mathrm{HF},i} - g_{\mathrm{LF},i}\big)\right], \qquad g_{\bullet,i} = (Y_{\bullet,i}-\hat{v})^+, \\[6pt]"
        r"\text{Tier-A+B policy:}\quad p_i &= \xi_i^{\mathrm{det}} + (1-\xi_i^{\mathrm{det}})\,\pi_i, \qquad \pi_i = \mathrm{clip}\!\Big(p_{\mathrm{Ney}}(\eta_i,w_i),\; \max\!\big(p_{\mathrm{floor}},\,\tfrac{g_{\mathrm{LF},i}}{L_{\max}}\big),\; p_{\max}\Big) > 0, \\[6pt]"
        r"\mathbb{E}\!\left[\frac{\xi_i}{p_i}\Delta_i \,\middle|\, \mathfrak{F}\right] &= \Delta_i \;\;(\text{exact unbiasedness!}), \qquad \mathrm{Var}_{\mathrm{HH}}(\hat{c}_{\mathrm{MFIS}}\mid\mathfrak{F}) = \frac{1}{(1-\alpha)^2(\sum w_i)^2}\sum_{i:\,\xi_i^{\mathrm{det}}=0} w_i^2\frac{1-\pi_i}{\pi_i}\Delta_i^2."
        r"\end{aligned}",
    ),
    "eq19": (
        "(19)",
        r"\begin{aligned}"
        r"\text{Counterexample (det. fallback only):}\quad &\mathrm{Bias}\big(\hat{c}_{\mathrm{det}}\big) = \frac{1}{1-\alpha}\,\mathbb{E}_p\!\Big[(g_{\mathrm{SG}}-g_{\mathrm{FEM}})\,\mathbf{1}\{\eta\le\eta^*\}\Big] \;\neq\; 0 \;\;(\mathbf{G22}:\;-14.5\%\text{ bias}), \\[6pt]"
        r"\text{Tier-C deterministic envelope:}\quad &\widehat{\mathrm{CVaR}}_\alpha^{\pm} = \hat{c}_{\mathrm{MFIS}}\big(Y_{\mathrm{LF}}\pm\hat{Q}_{1-\alpha}(\eta)\cdot\mathbf{1}\{\xi_i=0\}\big), \\[6pt]"
        r"\text{A24 leverage guard:}\quad &g_{\mathrm{CV},i} = g_{\mathrm{LF},i} + \frac{\xi_i}{p_i}(g_{\mathrm{HF},i}-g_{\mathrm{LF},i}) \ge -\frac{1-p_i}{p_i}g_{\mathrm{LF},i} \ge -L_{\max} \quad\big(\text{with }L_{\max}=4.0\big)."
        r"\end{aligned}",
    ),
    "eq20": (
        "(20)",
        r"\begin{aligned}"
        r"\rho_t(\omega) &= \frac{q_t(\omega)}{p(\omega)} = \frac{q_{\mathrm{ep},t}(\theta_{\mathrm{ep}})}{p_{\mathrm{ep}}(\theta_{\mathrm{ep}})}\cdot\frac{w_{q,t}[c]}{w_p[c]}\cdot\frac{q_{\mathrm{mag},t}(M)}{p_{\mathrm{mag}}(M)}\cdot\frac{q_{\mathrm{joint},t}(\varepsilon,\mathbf{z}_{\mathrm{gm}}\mid\mathrm{ctx})}{p_{\mathrm{joint}}(\varepsilon,\mathbf{z}_{\mathrm{gm}})}, \\[6pt]"
        r"w_i^{\mathrm{DM}} &= \frac{p(\omega_i)}{\frac{1}{T}\sum_{t=1}^{T} q_t(\omega_i)} = \frac{T}{\sum_{t=1}^{T}\rho_t(\omega_i)} \;\le\; W_{\max} := \left[\varepsilon_{\mathrm{def}}\cdot 0.25 \cdot \varepsilon_{\mathrm{def}} \cdot \min_t\frac{\beta_{q,t}\,\mathrm{norm}_p}{\beta_p\,\mathrm{norm}_{q,t}}\right]^{-1}, \\[6pt]"
        r"\mathbf{G11':}\quad &\hat{k}_{\mathrm{ZS}} < 0.5 \;\;\land\;\; \frac{\max_i w_i}{\bar{w}} \le W_{\max} \;\;\land\;\; \frac{\mathrm{ESS}}{N} \ge \frac{1}{W_{\max}} \;\;(\text{finite variance \& CLT certificate})."
        r"\end{aligned}",
    ),
    "eq21": (
        "(21)",
        r"\begin{aligned}"
        r"\hat{k}_{\mathrm{ZS}} &= -\frac{1}{M}\sum_{j=1}^{M}\ln(1-\hat{\theta}_{\mathrm{EB}} x_j), \qquad \hat{\theta}_{\mathrm{EB}} = \frac{\sum_m \theta_m \exp(\ell(\theta_m)-\ell_{\max})}{\sum_m \exp(\ell(\theta_m)-\ell_{\max})} \quad (\text{Zhang--Stephens 2009}), \\[6pt]"
        r"\mathrm{ESS} &= \frac{(\sum_i w_i)^2}{\sum_i w_i^2}, \qquad \mathrm{mono\_viol} = \sum_k \max\!\big(0,\,\hat{F}_{\mathrm{MFIS}}(v_k)-\hat{F}_{\mathrm{MFIS}}(v_{k+1})\big) \;\;(\text{A26 exact step CDF})."
        r"\end{aligned}",
    ),
    "eq22": (
        "(22)",
        r"\begin{aligned}"
        r"F_W^{\mathrm{Pois}}(y) &= \exp\!\big(-\Lambda\,P(Y>y)\big), \qquad F_W^{\mathrm{NB}}(y;r) = \left(1 + \frac{\Lambda\,P(Y>y)}{r}\right)^{\!-r} \;\xrightarrow{\,r\to\infty\,}\; F_W^{\mathrm{Pois}}(y), \\[6pt]"
        r"\text{Non-degeneracy (A29):}\quad &\mathrm{VaR}_\alpha(W) > 0 \;\Longleftrightarrow\; \Lambda\,P(Y>0) > -\ln\alpha \approx 0.01005\;\;(\alpha=0.99), \\[6pt]"
        r"\text{Comonotone bracket (A30):}\quad &\mathrm{CVaR}_\alpha\!\big(W_{\mathrm{como}}\big) \le \mathrm{CVaR}_\alpha\!\big(W_{\mathrm{true}}\big) \le \mathrm{CVaR}_\alpha\!\big(W_{\mathrm{iid}}\big), \quad P(W_{\mathrm{como}}>y)=P(N\ge 1)P(Y>y)."
        r"\end{aligned}",
    ),
    "eq23": (
        "(23)",
        r"\begin{aligned}"
        r"\mathrm{CVaR}_\alpha^{\mathrm{pred}}(b) &= \mathrm{CVaR}_\alpha\!\Big(\sum_{k=1}^{K} \omega_k\,P(W\mid\theta_k)\Big) \;\neq\; \mathbb{E}_b\!\big[\mathrm{CVaR}_\alpha(W\mid\theta)\big] = \sum_{k=1}^{K}\omega_k\,\mathrm{CVaR}_\alpha(W\mid\theta_k) \;\;(\text{A32}), \\[6pt]"
        r"p_{\mathrm{pred}}(o\mid b,a) &= \sum_{k=1}^{K}\omega_k\,\mathcal{N}_{[0,1]}\!\big(o;\,D_k,\sigma_a^2\big) \;\;(\text{A34: exact 17-pt mixture quadrature}), \\[6pt]"
        r"\mathrm{VoI}_{\mathrm{gross}}(b,a_{\mathrm{insp}}) &= \min_{a\in\mathcal{A}_{\mathrm{phys}}} J(b,a) \;-\; \mathbb{E}_{o\sim p_{\mathrm{pred}}}\!\left[\min_{a\in\mathcal{A}_{\mathrm{phys}}} J(b_o,a)\right] \quad (\text{A33: signed; non-linear }J\text{ allows }<0!)."
        r"\end{aligned}",
    ),
    "eq24": (
        "(24)",
        r"\begin{aligned}"
        r"\text{Exact MCKP DP (A36):}\quad &\max_{\{a_s\in\mathcal{A}_s\}_{s=1}^{S}}\; \sum_{s=1}^{S} G_s(a_s) \qquad \text{s.t.}\qquad \sum_{s=1}^{S} c_s(a_s) \le B_{\mathrm{emerg}}, \\[6pt]"
        r"\mathrm{DP}[s][b] &= \max_{a\in\mathcal{A}_s:\, c_s(a)\le b}\Big\{\mathrm{DP}[s-1]\big[b - c_s(a)\big] + G_s(a)\Big\} \qquad \big(O(S\cdot|\mathcal{A}|\cdot B/\Delta b),\;\text{zero duality gap}\big)."
        r"\end{aligned}",
    ),
    "eq25": (
        "(25)",
        r"\begin{aligned}"
        r"\text{Eigenvalue sensitivity:}\quad &\frac{\partial \omega_m^2}{\partial \theta_e} = \boldsymbol{\phi}_m^\top\!\left(\frac{\partial \mathbf{K}_L}{\partial\theta_e} - \omega_m^2\frac{\partial \mathbf{M}_L}{\partial\theta_e}\right)\!\boldsymbol{\phi}_m \qquad (\text{exact, no eigensolver AD!}), \\[6pt]"
        r"\text{Danskin's theorem:}\quad &\frac{\partial \lambda_y}{\partial M_{y,e}} = \mathbf{1}\{e \in \mathcal{E}_{\mathrm{bind}}\}\,\frac{1}{\|\mathbf{s}_e(\mathbf{u}^{(1)})\|_\infty}, \qquad "
        r"\frac{\partial \mathrm{CVaR}_\alpha}{\partial\theta_e} = \mathbb{E}\!\left[\frac{\partial Y}{\partial\theta_e} \,\middle|\, Y > \mathrm{VaR}_\alpha\right] \;\;(\text{Envelope theorem, }O(|\mathcal{E}|))."
        r"\end{aligned}",
    ),
    "eqP1": (
        "(P1)",
        r"\begin{aligned}"
        r"\lambda(t, \mathbf{x}, M \mid \mathcal{H}_t) &:= \lim_{\Delta t,\Delta\mathbf{x},\Delta M \to 0} \frac{\mathbb{P}\!\big(\text{event in }[t,t+\Delta t)\times\Delta\mathbf{x}\times\Delta M \mid \mathcal{H}_t\big)}{\Delta t\,\Delta\mathbf{x}\,\Delta M}, \\[6pt]"
        r"\lambda_{\mathrm{ETAS}}(t \mid \mathcal{H}_t) &= \underbrace{\mu_{\mathrm{bg}}}_{\text{background}} \;+\; \sum_{t_i < t} \underbrace{K_0\,10^{\alpha(M_i - M_c)}}_{\text{Utsu productivity}}\;\underbrace{\frac{1}{(t - t_i + \tau_0)^p}}_{\text{Omori--Utsu decay}}."
        r"\end{aligned}",
    ),
    "eqP2": (
        "(P2)",
        r"\begin{aligned}"
        r"\text{Gamma--Poisson Mixture:}\quad &N\mid\tilde{\Lambda}\sim\mathrm{Poisson}(\tilde{\Lambda}),\quad \tilde{\Lambda}\sim\mathrm{Gamma}\!\Big(r,\;\frac{r}{\Lambda}\Big) \;\Longrightarrow\; N \sim \mathrm{NegBin}(\Lambda, r), \\[6pt]"
        r"\mathbb{E}[N] &= \Lambda, \qquad \mathrm{Var}(N) = \Lambda + \frac{\Lambda^2}{r}, \qquad \mathrm{Fano\,(Dispersion)} = \frac{\mathrm{Var}(N)}{\mathbb{E}[N]} = 1 + \frac{\Lambda}{r} \;\xrightarrow{r\to\infty}\; 1."
        r"\end{aligned}",
    ),
    "eqP3": (
        "(P3)",
        r"\begin{aligned}"
        r"\text{Kolmogorov--Smirnov (G01):}\quad &D_n = \sup_{u\in[0,1]}\big|\hat{F}_{\mathrm{PIT}}(u) - u\big|, \qquad p_{\mathrm{KS}} = \mathbb{P}_{H_0}\!\big(D_n^{\mathrm{null}} \ge D_n\big), \\[6pt]"
        r"\text{CSEP S-Test (G05):}\quad &\zeta = \frac{1}{M_{\mathrm{sim}}}\sum_{m=1}^{M_{\mathrm{sim}}} \mathbf{1}\!\big\{S_{\mathrm{sim}}^{(m)} \le S_{\mathrm{obs}}\big\}, \qquad S_{\mathrm{obs}} = \sum_{i=1}^{N_{\mathrm{obs}}}\ln \hat{p}_{\mathrm{cell}}(x_i) \quad (\text{pass if }\zeta \ge 0.05)."
        r"\end{aligned}",
    ),
    "eqP4": (
        "(P4)",
        r"\begin{aligned}"
        r"\text{Pinball (Quantile) Loss:}\quad &\rho_\tau(e - q) = \max\!\big(\tau(e-q),\;(\tau-1)(e-q)\big), \qquad \tau = 1 - \alpha = 0.90, \\[6pt]"
        r"\text{Split-Conformal Bound (G20):}\quad &c_{\mathrm{conf}} = \mathrm{Quantile}_{\frac{\lceil(n_{\mathrm{conf}}+1)(1-\alpha)\rceil}{n_{\mathrm{conf}}}}\!\left\{\frac{e_j}{\hat{q}_\tau(\eta_j)}\right\}_{j=1}^{n_{\mathrm{conf}}} \;\Longrightarrow\; \mathbb{P}\!\big(e_{\mathrm{new}} \le c_{\mathrm{conf}}\hat{q}_\tau(\eta_{\mathrm{new}})\big) \ge 1 - \alpha."
        r"\end{aligned}",
    ),
}


def render_all_equations(dpi: int = 250) -> dict[str, dict]:
    """Compile all display equations in a single multi-page local LaTeX run -> 8-bit alpha Retina PNG.

    Falls back cleanly to cached Retina PNG equations inside docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html
    when running on a minimal GPU/Windows host without TeX Live (latex + dvipng).
    """
    keys = list(EQUATIONS.keys())
    latex_bin = shutil.which("latex")
    dvipng_bin = shutil.which("dvipng")
    if not (latex_bin and dvipng_bin):
        cached_html = Path(__file__).resolve().parent.parent / "docs" / "agentic_psha" / "eq_jepa_seisgno_architecture_and_stats.html"
        if cached_html.exists():
            htxt = cached_html.read_text(encoding="utf-8")
            hits = {
                m.group(1): (m.group(2), float(m.group(3)))
                for m in re.finditer(
                    r'id="(eq[^"]+)"[^>]*>.*?data:image/png;base64,([A-Za-z0-9+/=]+)"\s+style="width:([0-9.]+)px;',
                    htxt,
                )
            }
            if all(k in hits for k in keys):
                rendered_cached: dict[str, dict] = {}
                for k in keys:
                    b64_str, w_px = hits[k]
                    raw_bytes = base64.b64decode(b64_str)
                    im = Image.open(io.BytesIO(raw_bytes))
                    rendered_cached[k] = {
                        "tag": EQUATIONS[k][0],
                        "tex": EQUATIONS[k][1],
                        "b64": b64_str,
                        "w": w_px,
                        "h": round(im.height / 2.55, 1),
                        "bytes": len(raw_bytes),
                    }
                return rendered_cached
        raise RuntimeError("latex and dvipng are required to compile equations when no cached HTML is present.")

    pages = [f"\\[{EQUATIONS[k][1]}\\]\n\\clearpage\n" for k in keys]
    doc = (
        r"\documentclass[12pt]{article}" "\n"
        r"\usepackage[paperwidth=44cm,paperheight=22cm,margin=1cm]{geometry}" "\n"
        r"\usepackage[T1]{fontenc}" "\n"
        r"\usepackage{lmodern}" "\n"
        r"\usepackage{amsmath,amssymb,bm}" "\n"
        r"\pagestyle{empty}" "\n"
        r"\begin{document}" "\n"
        + "".join(pages)
        + r"\end{document}" "\n"
    )
    rendered: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tex_path = os.path.join(td, "eqs.tex")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(doc)
        r1 = subprocess.run(
            [latex_bin, "-interaction=nonstopmode", "-output-directory", td, tex_path],
            capture_output=True, text=True,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"latex failed:\n{r1.stdout[-2500:]}")
        dvi_path = os.path.join(td, "eqs.dvi")
        out_pat = os.path.join(td, "eq_%d.png")
        r2 = subprocess.run(
            [dvipng_bin, "-T", "tight", "-D", str(dpi),
             "-bg", "rgb 1.0 1.0 1.0", "-fg", "rgb 0.0 0.0 0.0", "-q", "-o", out_pat, dvi_path],
            capture_output=True, text=True,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"dvipng failed:\n{r2.stderr}")
        for idx, k in enumerate(keys, start=1):
            p = os.path.join(td, f"eq_{idx}.png")
            gray = np.array(Image.open(p).convert("L"), dtype=np.uint8)
            alpha = 255 - gray
            rgba = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
            rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 15, 23, 42, alpha
            im = Image.fromarray(rgba, mode="RGBA")
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            rendered[k] = {
                "tag": EQUATIONS[k][0],
                "tex": EQUATIONS[k][1],
                "b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "w": round(im.width / 2.55, 1),
                "h": round(im.height / 2.55, 1),
                "bytes": len(buf.getvalue()),
            }
    return rendered


# ---------------------------------------------------------------------------
# 2. Six Bespoke Publication-Grade Inline SVG Technical Drawings
# ---------------------------------------------------------------------------

def build_svg_drawings() -> dict[str, str]:
    """Return 6 crisp, self-contained inline SVG technical diagrams (zero external assets)."""

    # DRAWING 1: End-to-End Factorized L0 -> L5 Agentic H-JEPA + SeisGNO Architecture
    svg_arch = """<svg viewBox="0 0 1120 500" class="tech-svg" role="img" aria-label="EQ-JEPA plus SeisGNO End-to-End Architecture">
  <defs>
    <marker id="arw-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e40af"/>
    </marker>
    <marker id="arw-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/>
    </marker>
    <marker id="arw-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b91c1c"/>
    </marker>
    <marker id="arw-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9"/>
    </marker>
    <linearGradient id="g-l0" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#eff6ff"/><stop offset="100%" stop-color="#dbeafe"/></linearGradient>
    <linearGradient id="g-l2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ecfeff"/><stop offset="100%" stop-color="#cffafe"/></linearGradient>
    <linearGradient id="g-l3" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f5f3ff"/><stop offset="100%" stop-color="#ede9fe"/></linearGradient>
    <linearGradient id="g-l4" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ecfdf5"/><stop offset="100%" stop-color="#d1fae5"/></linearGradient>
    <linearGradient id="g-l5" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fffbeb"/><stop offset="100%" stop-color="#fef3c7"/></linearGradient>
  </defs>

  <rect x="8" y="8" width="1104" height="484" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14.5" font-weight="800" fill="#0f172a">Drawing 1 — Factorized Agentic EQ-JEPA (L0 → L5) + SeisGNO Structural Operator: Contracts, Invariants I1–I5 &amp; Feedback Loops</text>

  <!-- Causal Firewall Banner (I1) -->
  <rect x="26" y="48" width="600" height="24" rx="5" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="326" y="64" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">EXOGENOUS HAZARD WORLD MODEL (Strict I1 Firewall: ∂λ_L0 / ∂a_t ≡ 0 — Actions NEVER Perturb Seismicity)</text>
  <rect x="640" y="48" width="454" height="24" rx="5" fill="#fef2f2" stroke="#fca5a5" stroke-width="1"/>
  <text x="867" y="64" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b">ACTION-CONDITIONED STRUCTURAL MECHANICS, TAIL ESTIMATION &amp; CONTROL</text>
  <line x1="633" y1="46" x2="633" y2="338" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>

  <!-- L0 Box -->
  <rect x="26" y="88" width="186" height="224" rx="10" fill="url(#g-l0)" stroke="#2563eb" stroke-width="1.7"/>
  <rect x="26" y="88" width="186" height="28" rx="10" fill="#1d4ed8"/>
  <text x="119" y="106" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">L0 · Two-Scale H-JEPA</text>
  <text x="38" y="134" font-size="10.2" font-weight="700" fill="#1e3a8a">Inputs: Raw Catalog H_t</text>
  <text x="38" y="150" font-size="9.6" fill="#334155">• Slow 5-yr GRU (z_slow)</text>
  <text x="38" y="165" font-size="9.6" fill="#334155">• Fast Transformer (z_fast)</text>
  <text x="38" y="180" font-size="9.6" fill="#334155">• Shifted-Time EMA (A3)</text>
  <text x="38" y="195" font-size="9.6" fill="#334155">• VICReg + SIGReg (G03)</text>
  <text x="38" y="210" font-size="9.6" fill="#334155">• BG-only Kostrov (A4)</text>
  <text x="38" y="225" font-size="9.6" fill="#334155">• Endogenous NB r(z_t)</text>
  <rect x="35" y="242" width="168" height="58" rx="6" fill="#ffffff" stroke="#93c5fd"/>
  <text x="119" y="258" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1d4ed8">Typed Output Contract</text>
  <text x="119" y="273" text-anchor="middle" font-size="9.2" fill="#0f172a">Λ(t,Δ), r(z_t), b(z), M_max</text>
  <text x="119" y="288" text-anchor="middle" font-size="8.8" fill="#475569">I2 exact additivity (err = 0)</text>

  <!-- L1 Box -->
  <rect x="234" y="88" width="176" height="224" rx="10" fill="url(#g-l0)" stroke="#0284c7" stroke-width="1.7"/>
  <rect x="234" y="88" width="176" height="28" rx="10" fill="#0369a1"/>
  <text x="322" y="106" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">L1 · Anisotropic Space</text>
  <text x="246" y="134" font-size="10.2" font-weight="700" fill="#0c4a6e">Fault-Aligned Mixture</text>
  <text x="246" y="150" font-size="9.6" fill="#334155">• K rotated Gaussians</text>
  <text x="246" y="165" font-size="9.6" fill="#334155">  (μ, σ_maj, σ_min, θ_k)</text>
  <text x="246" y="180" font-size="9.6" fill="#334155">• Smoothed BG floor ε_bg</text>
  <text x="246" y="195" font-size="9.6" fill="#334155">• Exact Gauss-Legendre</text>
  <text x="246" y="210" font-size="9.6" fill="#334155">  p_in_disc &amp; depth (A6)</text>
  <text x="246" y="225" font-size="9.6" fill="#334155">• Clustered ETAS S-test</text>
  <rect x="243" y="242" width="158" height="58" rx="6" fill="#ffffff" stroke="#7dd3fc"/>
  <text x="322" y="258" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0369a1">Typed Output Contract</text>
  <text x="322" y="273" text-anchor="middle" font-size="9.2" fill="#0f172a">f(lon,lat,z), R_hyp, Λ_eng</text>
  <text x="322" y="288" text-anchor="middle" font-size="8.8" fill="#475569">Exact density cancellation</text>

  <!-- L2 Box -->
  <rect x="432" y="88" width="190" height="224" rx="10" fill="url(#g-l2)" stroke="#0891b2" stroke-width="1.7"/>
  <rect x="432" y="88" width="190" height="28" rx="10" fill="#0e7490"/>
  <text x="527" y="106" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">L2 · Latent GM Generator</text>
  <text x="444" y="134" font-size="10.2" font-weight="700" fill="#155e75">Cond. Spectrum + Wavelet</text>
  <text x="444" y="150" font-size="9.6" fill="#334155">• AvgSa anchor ε ~ N(0,1)</text>
  <text x="444" y="165" font-size="9.6" fill="#334155">• Baker-Jayaram PCA z_gm</text>
  <text x="444" y="180" font-size="9.6" fill="#334155">• Exact PSA H_psa(ω) (A11)</text>
  <text x="444" y="195" font-size="9.6" fill="#334155">• Afshari-Stewart D_5-95</text>
  <text x="444" y="210" font-size="9.6" fill="#334155">  (3.1s M5 → 28.3s M7.5)</text>
  <text x="444" y="225" font-size="9.6" fill="#334155">• Broadband match (G13)</text>
  <rect x="441" y="242" width="172" height="58" rx="6" fill="#ffffff" stroke="#67e8f9"/>
  <text x="527" y="258" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0e7490">Typed Output Contract</text>
  <text x="527" y="273" text-anchor="middle" font-size="9.2" fill="#0f172a">Sa(T_1..40), a_g(t), p/q</text>
  <text x="527" y="288" text-anchor="middle" font-size="8.8" fill="#475569">Exact Girsanov IW (G08)</text>

  <!-- L3 SeisGNO Box -->
  <rect x="646" y="88" width="212" height="224" rx="10" fill="url(#g-l3)" stroke="#7c3aed" stroke-width="2.0"/>
  <rect x="646" y="88" width="212" height="28" rx="10" fill="#6d28d9"/>
  <text x="752" y="106" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">L3 · SeisGNO + FEM Oracle</text>
  <text x="658" y="134" font-size="10.2" font-weight="700" fill="#4c1d95">Physics-Guided GNO (Fid 3)</text>
  <text x="658" y="150" font-size="9.6" fill="#334155">• Frame Graph G + K_G (P-Δ)</text>
  <text x="658" y="165" font-size="9.6" fill="#334155">• Residual-on-Linear (G16)</text>
  <text x="658" y="180" font-size="9.6" fill="#334155">• Modal Spectral Op. (Prop 1)</text>
  <text x="658" y="195" font-size="9.6" fill="#334155">• Member GSM-PICNN (G17)</text>
  <text x="658" y="210" font-size="9.6" fill="#334155">• Energy Projection (G18)</text>
  <text x="658" y="225" font-size="9.6" fill="#334155">• Online η &amp; Q̂(η) → NLTHA</text>
  <rect x="655" y="242" width="194" height="58" rx="6" fill="#ffffff" stroke="#c4b5fd"/>
  <text x="752" y="258" text-anchor="middle" font-size="9.5" font-weight="700" fill="#6d28d9">Typed Output Contract</text>
  <text x="752" y="273" text-anchor="middle" font-size="9.2" fill="#0f172a">u*(t), IDR, RIDR, PFA, η, Y</text>
  <text x="752" y="288" text-anchor="middle" font-size="8.8" fill="#475569">Zero-shot 3S–6S → 8S–12S</text>

  <!-- L4 Box -->
  <rect x="880" y="88" width="214" height="106" rx="10" fill="url(#g-l4)" stroke="#059669" stroke-width="1.8"/>
  <rect x="880" y="88" width="214" height="26" rx="10" fill="#047857"/>
  <text x="987" y="105" text-anchor="middle" font-size="11.2" font-weight="800" fill="#ffffff">L4 · DM-AMIS + Tier A/B/C MFIS</text>
  <text x="892" y="130" font-size="9.4" fill="#064e3b">• 4-Level Cornuet DM weights w_i ≤ W_max</text>
  <text x="892" y="145" font-size="9.4" fill="#064e3b">• Tier-A (p=1) + Tier-B (π_i&gt;0) Unbiased</text>
  <text x="892" y="160" font-size="9.4" fill="#064e3b">• Fissler–Ziegel (I3) &amp; PSIS k̂_ZS (G11')</text>
  <text x="892" y="176" font-size="9.4" font-weight="700" fill="#047857">→ VaR_α, CVaR_α, [CVaR⁻, CVaR⁺]</text>

  <!-- L5 Box -->
  <rect x="880" y="206" width="214" height="106" rx="10" fill="url(#g-l5)" stroke="#d97706" stroke-width="1.8"/>
  <rect x="880" y="206" width="214" height="26" rx="10" fill="#b45309"/>
  <text x="987" y="223" text-anchor="middle" font-size="11.2" font-weight="800" fill="#ffffff">L5 · POMDP-MPC &amp; Retrofit</text>
  <text x="892" y="248" font-size="9.4" fill="#78350f">• CRN-Safe Particle Belief b_t (A31)</text>
  <text x="892" y="263" font-size="9.4" fill="#78350f">• Exact 17-pt Mixture Signed VoI (A33/34)</text>
  <text x="892" y="278" font-size="9.4" fill="#78350f">• Exact MCKP DP Portfolio Allocator (A36)</text>
  <text x="892" y="294" font-size="9.4" font-weight="700" fill="#b45309">• O(|E|) Danskin/Eig Graph Retrofit</text>

  <!-- Forward Pipeline Arrows -->
  <line x1="212" y1="196" x2="232" y2="196" stroke="#1e40af" stroke-width="2.2" marker-end="url(#arw-b)"/>
  <line x1="410" y1="196" x2="430" y2="196" stroke="#1e40af" stroke-width="2.2" marker-end="url(#arw-b)"/>
  <line x1="622" y1="196" x2="644" y2="196" stroke="#1e40af" stroke-width="2.2" marker-end="url(#arw-b)"/>
  <line x1="858" y1="142" x2="878" y2="142" stroke="#047857" stroke-width="2.2" marker-end="url(#arw-g)"/>
  <line x1="987" y1="194" x2="987" y2="204" stroke="#047857" stroke-width="2.2" marker-end="url(#arw-g)"/>

  <!-- 3 Feedback Loops at Bottom -->
  <!-- Loop 1: L4 -> L0/L1/L2 IS Proposal Adaptation (does NOT change true p!) -->
  <path d="M 935 312 L 935 362 L 119 362 L 119 314" fill="none" stroke="#047857" stroke-width="1.7" stroke-dasharray="5,3" marker-end="url(#arw-g)"/>
  <rect x="275" y="348" width="470" height="24" rx="5" fill="#ecfdf5" stroke="#6ee7b7"/>
  <text x="510" y="364" text-anchor="middle" font-size="9.8" font-weight="700" fill="#065f46">Feedback Loop 1 (L4 → L0/L1/L2): Adaptive 4-Level DM-AMIS Proposal q_t ONLY — True Measure p Unchanged (I4/I5)</text>

  <!-- Loop 2: L3/L4 Online η -> FEM Oracle Query -->
  <path d="M 880 172 L 866 172 L 866 398 L 752 398 L 752 314" fill="none" stroke="#6d28d9" stroke-width="1.7" marker-end="url(#arw-p)"/>
  <rect x="596" y="386" width="290" height="22" rx="5" fill="#f5f3ff" stroke="#c4b5fd"/>
  <text x="741" y="401" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">Loop 2 (L4 ↔ L3): Tier-A (η&gt;η*) + Tier-B (π_i) Oracle Queries</text>

  <!-- Loop 3: L5 -> L3 Action / Retrofit / SHM Belief Update -->
  <path d="M 987 312 L 987 428 L 725 428 L 725 314" fill="none" stroke="#b91c1c" stroke-width="1.8" marker-end="url(#arw-r)"/>
  <rect x="655" y="416" width="420" height="22" rx="5" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="865" y="431" text-anchor="middle" font-size="9.5" font-weight="700" fill="#991b1b">Loop 3 (L5 → L3 ONLY): Actions Update Asset Graph G &amp; Belief b(θ_a) — Strictly Right of I1</text>

  <!-- Five Invariants Footer Strip -->
  <rect x="26" y="452" width="1068" height="28" rx="6" fill="#0f172a"/>
  <text x="560" y="470" text-anchor="middle" font-size="10.0" font-weight="700" fill="#f8fafc">5 Hard Invariants:   I1 Exogeneity (∂λ/∂a≡0)  ·  I2 Temporal Additivity  ·  I3 Fissler–Ziegel Joint Elicitability  ·  I4 Unbiased IS/MFIS (G22)  ·  I5 Bounded DM Weights (k̂_ZS&lt;0.5, max w/w̄≤W_max)</text>
</svg>"""

    # DRAWING 2: L0 Two-Scale H-JEPA Internals & Anisotropic Point-Process Decoder
    svg_l0 = """<svg viewBox="0 0 1120 420" class="tech-svg" role="img" aria-label="L0 Two-Scale H-JEPA Internals">
  <defs>
    <marker id="a2-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#1d4ed8"/></marker>
    <marker id="a2-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#0f766e"/></marker>
    <marker id="a2-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#b91c1c"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="404" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 2 — L0 Two-Scale H-JEPA Latent World Model, Shifted-Issue-Time EMA Target, Anti-Collapse &amp; Point-Process Head</text>

  <!-- Inputs Column -->
  <rect x="28" y="58" width="184" height="106" rx="9" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="120" y="78" text-anchor="middle" font-size="11" font-weight="800" fill="#1e3a8a">Slow Context (5-yr)</text>
  <text x="40" y="98" font-size="9.5" fill="#334155">Monthly 20-step sequence:</text>
  <text x="40" y="114" font-size="9.4" fill="#334155">• log(1 + monthly counts)</text>
  <text x="40" y="129" font-size="9.4" fill="#334155">• log M_0 moment release</text>
  <text x="40" y="144" font-size="9.4" fill="#334155">• b-value &amp; spatial spread</text>

  <rect x="28" y="182" width="184" height="122" rx="9" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <text x="120" y="202" text-anchor="middle" font-size="11" font-weight="800" fill="#115e59">Fast Context (Last 256 ev)</text>
  <text x="40" y="222" font-size="9.5" fill="#334155">Raw catalog events ≤ t_issue:</text>
  <text x="40" y="238" font-size="9.4" fill="#334155">• (lon, lat, depth, M_i)</text>
  <text x="40" y="253" font-size="9.4" fill="#334155">• Multi-scale Omori kernels</text>
  <text x="40" y="268" font-size="9.4" fill="#334155">• Time2Vec + log(Δt) Fourier</text>
  <text x="40" y="283" font-size="9.4" fill="#334155">• Productivity 10^(α(M−M_c))</text>

  <rect x="28" y="320" width="184" height="72" rx="9" fill="#fef2f2" stroke="#ef4444" stroke-width="1.4" stroke-dasharray="5,3"/>
  <text x="120" y="340" text-anchor="middle" font-size="10.5" font-weight="800" fill="#991b1b">Shifted Target View (A3)</text>
  <text x="40" y="358" font-size="9.2" fill="#7f1d1d">Catalog events at t + Δt</text>
  <text x="40" y="374" font-size="9.2" fill="#7f1d1d">(Genuine future state, no echo)</text>

  <!-- Encoders Column -->
  <rect x="248" y="68" width="166" height="84" rx="9" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.6"/>
  <text x="331" y="92" text-anchor="middle" font-size="11" font-weight="800" fill="#1e3a8a">Slow GRU Encoder</text>
  <text x="331" y="110" text-anchor="middle" font-size="9.6" fill="#1e40af">E_slow → z_slow ∈ ℝ³²</text>
  <text x="331" y="128" text-anchor="middle" font-size="9.0" fill="#334155">Tectonic loading regime</text>

  <rect x="248" y="190" width="166" height="102" rx="9" fill="#ccfbf1" stroke="#0f766e" stroke-width="1.6"/>
  <text x="331" y="214" text-anchor="middle" font-size="11" font-weight="800" fill="#115e59">Fast Event Transformer</text>
  <text x="331" y="232" text-anchor="middle" font-size="9.6" fill="#0f766e">E_fast → z_fast ∈ ℝ⁶⁴</text>
  <text x="331" y="250" text-anchor="middle" font-size="9.0" fill="#334155">4-head attention +</text>
  <text x="331" y="264" text-anchor="middle" font-size="9.0" fill="#334155">Omori attention pooling</text>

  <rect x="248" y="320" width="166" height="72" rx="9" fill="#fee2e2" stroke="#b91c1c" stroke-width="1.5"/>
  <text x="331" y="343" text-anchor="middle" font-size="10.5" font-weight="800" fill="#991b1b">EMA Target Encoder</text>
  <text x="331" y="360" text-anchor="middle" font-size="9.4" fill="#7f1d1d">θ̄ ← 0.996θ̄ + 0.004θ</text>
  <text x="331" y="376" text-anchor="middle" font-size="9.2" fill="#7f1d1d">stop_grad(z_target)</text>

  <!-- JEPA Predictor & Anti-Collapse -->
  <rect x="454" y="126" width="194" height="114" rx="10" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.8"/>
  <text x="551" y="148" text-anchor="middle" font-size="11.2" font-weight="800" fill="#312e81">Latent JEPA Predictor</text>
  <text x="551" y="168" text-anchor="middle" font-size="9.8" fill="#3730a3">ẑ_{t+Δ} = P_φ(z_slow, z_fast, Δt)</text>
  <text x="551" y="188" text-anchor="middle" font-size="9.4" fill="#334155">• Predicts latent state, NOT pixels</text>
  <text x="551" y="204" text-anchor="middle" font-size="9.4" fill="#334155">• Epistemic MC-Dropout / Ens.</text>
  <text x="551" y="220" text-anchor="middle" font-size="9.4" fill="#334155">  yields θ_ep ~ p(θ_ep) for L4</text>

  <rect x="454" y="264" width="194" height="128" rx="10" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.6"/>
  <text x="551" y="286" text-anchor="middle" font-size="10.8" font-weight="800" fill="#5b21b6">Anti-Collapse &amp; Physics Losses</text>
  <text x="466" y="306" font-size="9.3" fill="#334155">1. L_JEPA: ||ẑ_{t+Δ} − sg(z_tgt)||²</text>
  <text x="466" y="322" font-size="9.3" fill="#334155">2. VICReg var + cov off-diag</text>
  <text x="466" y="338" font-size="9.3" fill="#334155">3. SIGReg Epps-Pulley CF (G03)</text>
  <text x="466" y="354" font-size="9.3" fill="#334155">   → PR = 17.32 ≥ 8.0</text>
  <text x="466" y="370" font-size="9.3" fill="#334155">4. BG-Only Kostrov Hinge (A4)</text>
  <text x="466" y="384" font-size="9.2" fill="#6d28d9">   Ṁ_bg / Ṁ_tect ∈ [0.5, 1.6]</text>

  <!-- Point Process Head Column -->
  <rect x="690" y="58" width="402" height="334" rx="11" fill="#f8fafc" stroke="#0f172a" stroke-width="1.8"/>
  <rect x="690" y="58" width="402" height="30" rx="11" fill="#0f172a"/>
  <text x="891" y="78" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">Anisotropic Spatio-Temporal Point-Process Decoder (Exact Janossy Likelihood)</text>

  <rect x="706" y="102" width="180" height="122" rx="8" fill="#eff6ff" stroke="#2563eb"/>
  <text x="796" y="121" text-anchor="middle" font-size="10.2" font-weight="800" fill="#1e3a8a">1. Temporal Rate Λ(t,Δ)</text>
  <text x="716" y="140" font-size="9.2" fill="#334155">BG: μ_bg(z_slow) · Δ</text>
  <text x="716" y="156" font-size="9.2" fill="#334155">Trig: c(z_fast)·exc·ln(1+Δ/τ₀)</text>
  <text x="716" y="172" font-size="9.1" font-weight="700" fill="#1d4ed8">A5: h zeroed in c(z_fast)</text>
  <text x="716" y="187" font-size="9.1" fill="#334155">⇒ Exact I2 additivity (0.00)</text>
  <text x="716" y="203" font-size="9.1" fill="#334155">OOF NB r(z_t) = softplus(W_r z)</text>
  <text x="716" y="217" font-size="8.9" fill="#047857">G01 PIT KS p = 0.309 ≥ 0.05</text>

  <rect x="898" y="102" width="180" height="122" rx="8" fill="#ecfeff" stroke="#0891b2"/>
  <text x="988" y="121" text-anchor="middle" font-size="10.2" font-weight="800" fill="#155e75">2. Magnitude Mark f(M)</text>
  <text x="908" y="140" font-size="9.2" fill="#334155">Truncated Gutenberg–Richter:</text>
  <text x="908" y="158" font-size="9.2" fill="#0f172a">f(M) = β e^{−β(M−M_c)} / norm</text>
  <text x="908" y="176" font-size="9.2" fill="#334155">• b(z) = β / ln 10 ∈ [0.65, 1.4]</text>
  <text x="908" y="192" font-size="9.2" fill="#334155">• M_max(z) ∈ [7.2, 8.5]</text>
  <text x="908" y="210" font-size="9.0" fill="#0e7490">Closed-form thinning p_mag</text>

  <rect x="706" y="236" width="372" height="142" rx="8" fill="#f0fdf4" stroke="#059669"/>
  <text x="892" y="256" text-anchor="middle" font-size="10.5" font-weight="800" fill="#065f46">3. Rotated-Fault Anisotropic Spatial + Depth Density f(lon, lat, z)</text>
  <!-- Mini fault schematic inside box -->
  <rect x="720" y="268" width="136" height="96" rx="6" fill="#ffffff" stroke="#a7f3d0"/>
  <ellipse cx="778" cy="316" rx="46" ry="11" transform="rotate(-32 778 316)" fill="#bbf7d0" stroke="#059669" stroke-width="1.4"/>
  <ellipse cx="808" cy="306" rx="28" ry="8" transform="rotate(42 808 306)" fill="#bfdbfe" stroke="#2563eb" stroke-width="1.2" opacity="0.8"/>
  <circle cx="778" cy="316" r="2.6" fill="#dc2626"/>
  <text x="788" y="357" text-anchor="middle" font-size="8.4" fill="#334155">Rotated fault ellipses + ε_bg</text>
  <!-- Right bullets -->
  <text x="870" y="282" font-size="9.3" fill="#334155">• K rotated Gaussians (θ_k, σ_maj ≫ σ_min)</text>
  <text x="870" y="298" font-size="9.3" fill="#334155">• + Historical KDE background floor</text>
  <text x="870" y="314" font-size="9.3" fill="#334155">• A1+A2: Unbiased HT subsample (N/n_sub)</text>
  <text x="870" y="330" font-size="9.3" fill="#334155">• A6: Exact Gauss–Legendre p_in_disc &amp;</text>
  <text x="870" y="344" font-size="9.3" fill="#334155">  unified U[z_min, z_max] depth density</text>
  <text x="870" y="362" font-size="9.3" font-weight="700" fill="#047857">• G05 Clustered ETAS S-Test: 91.6% pass</text>

  <!-- Connecting arrows -->
  <line x1="212" y1="110" x2="246" y2="110" stroke="#1d4ed8" stroke-width="2" marker-end="url(#a2-b)"/>
  <line x1="212" y1="242" x2="246" y2="242" stroke="#0f766e" stroke-width="2" marker-end="url(#a2-t)"/>
  <line x1="212" y1="356" x2="246" y2="356" stroke="#b91c1c" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#a2-r)"/>
  <line x1="414" y1="110" x2="452" y2="156" stroke="#1d4ed8" stroke-width="1.9" marker-end="url(#a2-b)"/>
  <line x1="414" y1="235" x2="452" y2="195" stroke="#0f766e" stroke-width="1.9" marker-end="url(#a2-t)"/>
  <line x1="414" y1="356" x2="452" y2="310" stroke="#b91c1c" stroke-width="1.8" marker-end="url(#a2-r)"/>
  <line x1="551" y1="240" x2="551" y2="262" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#a2-b)"/>
  <line x1="648" y1="183" x2="688" y2="183" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#a2-b)"/>
</svg>"""

    # DRAWING 3: L2 Latent-Indexable Ground-Motion Generator & Girsanov Tilt
    svg_l2 = """<svg viewBox="0 0 1120 380" class="tech-svg" role="img" aria-label="L2 Latent-Indexable Ground-Motion Generator">
  <defs>
    <marker id="a3-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#0e7490"/></marker>
    <marker id="a3-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#dc2626"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="364" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 3 — L2 Latent-Indexable Ground-Motion Generator, Afshari–Stewart Duration, Exact PSA &amp; Girsanov Tilt</text>

  <!-- Left Inputs -->
  <rect x="26" y="64" width="174" height="118" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="113" y="85" text-anchor="middle" font-size="10.8" font-weight="800" fill="#1e3a8a">Source &amp; Site (L0/L1)</text>
  <text x="38" y="106" font-size="9.5" fill="#334155">• Magnitude M_w</text>
  <text x="38" y="122" font-size="9.5" fill="#334155">• Hypocentral R_hyp (km)</text>
  <text x="38" y="138" font-size="9.5" fill="#334155">• Site V_S30 (m/s)</text>
  <text x="38" y="154" font-size="9.5" fill="#334155">→ μ_GMM(T), σ(T) on</text>
  <text x="38" y="169" font-size="9.3" fill="#1d4ed8">   40 periods [0.02, 5.0 s]</text>

  <rect x="26" y="200" width="174" height="148" rx="9" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
  <text x="113" y="220" text-anchor="middle" font-size="10.8" font-weight="800" fill="#991b1b">Latent Vector (IS-Tiltable!)</text>
  <text x="38" y="241" font-size="9.6" fill="#0f172a">u = (ε, z_gm) ∈ ℝ¹¹</text>
  <text x="38" y="259" font-size="9.3" fill="#334155">• Prior p: N(0, I₁₁)</text>
  <text x="38" y="275" font-size="9.3" fill="#b91c1c">• Proposal q: (1−ε_def)N(δ,I)</text>
  <text x="38" y="290" font-size="9.3" fill="#b91c1c">  + ε_def N(0, I)</text>
  <text x="38" y="309" font-size="9.3" font-weight="700" fill="#991b1b">Exact Girsanov Ratio:</text>
  <text x="38" y="325" font-size="9.1" fill="#0f172a">w = [(1−ε)e^{δᵀ(u−δ/2)}+ε]⁻¹</text>
  <text x="38" y="340" font-size="8.9" fill="#047857">Bounded: w ≤ 1/ε_def (G08)</text>

  <!-- Middle Box 1: Conditional Spectrum -->
  <rect x="236" y="64" width="246" height="284" rx="10" fill="#ecfeff" stroke="#0891b2" stroke-width="1.7"/>
  <rect x="236" y="64" width="246" height="27" rx="10" fill="#0e7490"/>
  <text x="359" y="82" text-anchor="middle" font-size="10.8" font-weight="800" fill="#ffffff">Conditional Spectrum (Baker–Jayaram 2008)</text>
  <text x="249" y="109" font-size="9.5" fill="#0f172a">ln Sa(T_p) = μ_p + σ_p[ρ_p ε + √(1−ρ_p²) b_pᵀ z_gm]</text>
  <text x="249" y="128" font-size="9.3" fill="#334155">• ε controls AvgSa amplitude anchor</text>
  <text x="249" y="144" font-size="9.3" fill="#334155">• z_gm ∈ ℝ¹⁰ spans conditional shape modes</text>
  <text x="249" y="160" font-size="9.3" fill="#334155">  (peak-to-valley, long-period pulse content)</text>
  <!-- Mini spectrum cartoon -->
  <rect x="252" y="174" width="214" height="114" rx="6" fill="#ffffff" stroke="#a5f3fc"/>
  <text x="359" y="189" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0e7490">Period-elongated tail shape (T₁ → 2T₁)</text>
  <path d="M 268 265 Q 295 200 330 220 Q 375 245 450 272" fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,2"/>
  <path d="M 268 260 Q 295 198 335 196 Q 382 195 450 250" fill="none" stroke="#dc2626" stroke-width="2.1"/>
  <line x1="330" y1="194" x2="330" y2="274" stroke="#2563eb" stroke-width="1" stroke-dasharray="3,2"/>
  <line x1="382" y1="194" x2="382" y2="274" stroke="#7c3aed" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="330" y="283" text-anchor="middle" font-size="8.2" fill="#2563eb">T₁</text>
  <text x="382" y="283" text-anchor="middle" font-size="8.2" fill="#7c3aed">2T₁</text>
  <text x="415" y="212" font-size="8.1" font-weight="700" fill="#dc2626">z_gm tilted</text>
  <text x="415" y="264" font-size="8.1" fill="#64748b">median</text>
  <text x="249" y="307" font-size="9.2" font-weight="700" fill="#047857">G06 max |sd−1| = 0.019 (&lt; 0.04)</text>
  <text x="249" y="323" font-size="9.2" font-weight="700" fill="#047857">G07 BJ corr RMSE = 0.047 (&lt; 0.08)</text>
  <text x="249" y="339" font-size="8.9" fill="#475569">Rank-10 PCA blend (60% empirical + 40% BJ)</text>

  <!-- Middle Box 2: Neural Wavelet-Packet Decoder -->
  <rect x="518" y="64" width="280" height="284" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.7"/>
  <rect x="518" y="64" width="280" height="27" rx="10" fill="#6d28d9"/>
  <text x="658" y="82" text-anchor="middle" font-size="10.8" font-weight="800" fill="#ffffff">Neural Wavelet-Packet Waveform Decoder</text>
  <text x="530" y="110" font-size="9.6" font-weight="700" fill="#4c1d95">Step 1 · Physical Envelope (A12 Fix)</text>
  <text x="530" y="126" font-size="9.2" fill="#334155">Afshari–Stewart (2016) duration D_{5-95}(M,R,V_S30)</text>
  <text x="530" y="141" font-size="9.1" fill="#6d28d9">M5.0 → 3.13 s   |   M7.5 → 28.34 s (9× ratio!)</text>
  <text x="530" y="164" font-size="9.6" font-weight="700" fill="#4c1d95">Step 2 · Non-Stationary Carrier &amp; Phase</text>
  <text x="530" y="180" font-size="9.2" fill="#334155">64 log-spaced carriers + z_gm phase/pulse modulation</text>
  <text x="530" y="195" font-size="9.2" fill="#334155">+ evolutionary frequency-drift chirp (high→low f)</text>
  <text x="530" y="218" font-size="9.6" font-weight="700" fill="#4c1d95">Step 3 · Exact PSA Iterative Matching (A11+A14)</text>
  <text x="530" y="234" font-size="9.2" fill="#334155">H_PSA(ω) = −ω₀² / (ω₀² − ω² + 2iζω₀ω)</text>
  <text x="530" y="249" font-size="9.2" fill="#334155">Calibrated across full broadband [0.2 T₁, 2.0 T₁]</text>
  <text x="530" y="264" font-size="9.2" fill="#334155">(fixes O(2ζ) absolute-accel mismatch!)</text>
  <!-- Mini accelerogram -->
  <rect x="534" y="276" width="248" height="58" rx="6" fill="#ffffff" stroke="#ddd6fe"/>
  <path d="M 544 305 L 558 304 L 568 296 L 576 318 L 584 285 L 592 328 L 600 282 L 608 325 L 617 290 L 626 320 L 636 293 L 646 316 L 657 298 L 668 312 L 680 301 L 695 309 L 714 303 L 736 306 L 770 305" fill="none" stroke="#6d28d9" stroke-width="1.5"/>
  <text x="658" y="329" text-anchor="middle" font-size="8.3" fill="#4c1d95">Realized accelerogram a_g(t) → G13 median log err = 0.070 (&lt; 0.12)</text>

  <!-- Right Output Contract -->
  <rect x="834" y="64" width="260" height="284" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.7"/>
  <rect x="834" y="64" width="260" height="27" rx="10" fill="#047857"/>
  <text x="964" y="82" text-anchor="middle" font-size="10.8" font-weight="800" fill="#ffffff">Downstream L3 &amp; L4 Contracts</text>
  <text x="848" y="114" font-size="10" font-weight="700" fill="#065f46">To L3 SeisGNO &amp; NLTHA:</text>
  <text x="848" y="132" font-size="9.3" fill="#334155">• Full time series a_g(t) (m/s²)</text>
  <text x="848" y="148" font-size="9.3" fill="#334155">• Broadband Sa(T_1..40) (g)</text>
  <text x="848" y="164" font-size="9.3" fill="#334155">• Duration D_{5-95} drives cumulative</text>
  <text x="848" y="178" font-size="9.3" fill="#334155">  hysteretic energy E_H &amp; collapse</text>
  <line x1="848" y1="196" x2="1080" y2="196" stroke="#a7f3d0"/>
  <text x="848" y="216" font-size="10" font-weight="700" fill="#065f46">To L4 DM-AMIS Importance Sampler:</text>
  <text x="848" y="234" font-size="9.3" fill="#334155">• Exact conditional density ratio</text>
  <text x="848" y="250" font-size="9.3" fill="#334155">  q_t(ε, z_gm | ctx) / p(ε, z_gm)</text>
  <text x="848" y="266" font-size="9.3" fill="#334155">• Zero bias on all 3 Girsanov moments</text>
  <text x="848" y="282" font-size="9.3" fill="#334155">• Guarantees factor lower bound ≥ ε_def</text>
  <text x="848" y="298" font-size="9.3" fill="#334155">  inside analytic W_max certificate (G11')</text>
  <rect x="848" y="312" width="232" height="24" rx="5" fill="#d1fae5" stroke="#059669"/>
  <text x="964" y="328" text-anchor="middle" font-size="9.2" font-weight="700" fill="#064e3b">No fixed 94-record bank exhaustion!</text>

  <!-- Arrows -->
  <line x1="200" y1="122" x2="234" y2="122" stroke="#0e7490" stroke-width="2" marker-end="url(#a3-c)"/>
  <line x1="200" y1="274" x2="234" y2="274" stroke="#dc2626" stroke-width="2" marker-end="url(#a3-r)"/>
  <line x1="482" y1="206" x2="516" y2="206" stroke="#0e7490" stroke-width="2.2" marker-end="url(#a3-c)"/>
  <line x1="798" y1="206" x2="832" y2="206" stroke="#0e7490" stroke-width="2.2" marker-end="url(#a3-c)"/>
</svg>"""

    # DRAWING 4: L3 SeisGNO Physics-Guided Graph Neural Operator (ALL 4 Amendments + 4 Round-2 Refinements!)
    svg_seisgno = """<svg viewBox="0 0 1120 490" class="tech-svg" role="img" aria-label="L3 SeisGNO Physics-Guided Graph Neural Operator">
  <defs>
    <marker id="a4-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#6d28d9"/></marker>
    <marker id="a4-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#047857"/></marker>
    <marker id="a4-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#b91c1c"/></marker>
    <marker id="a4-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#1d4ed8"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="474" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 4 — L3 SeisGNO Physics-Guided Graph Neural Operator (Jie Li 2026 + Claude-Gemini Amendments 1–4 &amp; GSM-PICNN)</text>

  <!-- Stage 1: RC Frame -> Graph & Condensation -->
  <rect x="24" y="54" width="214" height="256" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
  <rect x="24" y="54" width="214" height="26" rx="10" fill="#1d4ed8"/>
  <text x="131" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">1. RC Frame → Condensed Graph</text>
  <!-- Mini frame drawing -->
  <rect x="40" y="88" width="182" height="106" rx="6" fill="#ffffff" stroke="#bfdbfe"/>
  <!-- Ground line -->
  <line x1="58" y1="182" x2="204" y2="182" stroke="#334155" stroke-width="2.2"/>
  <!-- Columns & Beams (3-story 2-bay) -->
  <g stroke="#1d4ed8" stroke-width="2.2">
    <line x1="76" y1="182" x2="76" y2="104"/><line x1="131" y1="182" x2="131" y2="104"/><line x1="186" y1="182" x2="186" y2="104"/>
  </g>
  <g stroke="#7c3aed" stroke-width="2.4">
    <line x1="76" y1="156" x2="186" y2="156"/><line x1="76" y1="130" x2="186" y2="130"/><line x1="76" y1="104" x2="186" y2="104"/>
  </g>
  <!-- Plastic hinge dots -->
  <circle cx="76" cy="182" r="3.4" fill="#dc2626"/><circle cx="131" cy="182" r="3.4" fill="#dc2626"/><circle cx="186" cy="182" r="3.4" fill="#dc2626"/>
  <circle cx="76" cy="156" r="2.8" fill="#f59e0b"/><circle cx="186" cy="156" r="2.8" fill="#f59e0b"/>
  <!-- Story mass nodes -->
  <text x="202" y="108" font-size="8.2" font-weight="700" fill="#0f172a">u_N</text>
  <text x="202" y="134" font-size="8.2" font-weight="700" fill="#0f172a">u_2</text>
  <text x="202" y="160" font-size="8.2" font-weight="700" fill="#0f172a">u_1</text>
  <text x="131" y="98" text-anchor="middle" font-size="8.2" fill="#475569">Arbitrary N_s stories (3S–20S)</text>
  <text x="36" y="212" font-size="9.1" fill="#1e3a8a">• Static condensation K_L (Eq. 3)</text>
  <text x="36" y="227" font-size="9.1" fill="#1e3a8a">• Gravity P-Δ stiffness K_G (Am. 3)</text>
  <text x="36" y="242" font-size="9.1" fill="#1e3a8a">• Closed-form u_y, λ_y, η_eff (Eq. 6)</text>
  <text x="36" y="257" font-size="9.1" fill="#1e3a8a">• Buckingham Π₁, Π₂, Π₃ (Eqs. 4–7)</text>
  <text x="36" y="272" font-size="9.1" fill="#1e3a8a">• Rayleigh C_L (5% @ ω₁, ω₃, A18)</text>
  <text x="36" y="287" font-size="9.0" font-weight="700" fill="#047857">Virtual work: ||K_L−ΣBᵀkB||~1e-15</text>

  <!-- Stage 2: Residual-on-Linear + Topology-Adaptive Modal Spectral Operator -->
  <rect x="262" y="54" width="286" height="256" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.8"/>
  <rect x="262" y="54" width="286" height="26" rx="10" fill="#6d28d9"/>
  <text x="405" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">2. Residual-on-Linear Modal Spectral Operator</text>

  <!-- Upper track: Exact Linear Modal Response -->
  <rect x="276" y="90" width="258" height="44" rx="7" fill="#dbeafe" stroke="#2563eb"/>
  <text x="405" y="107" text-anchor="middle" font-size="9.7" font-weight="800" fill="#1e3a8a">Exact Parameter-Free Linear Modal u_lin(t)</text>
  <text x="405" y="123" text-anchor="middle" font-size="8.9" fill="#1e40af">u_lin = Σ φ_m q_m(t) via FFT H_m(ω)  [Exact Gate G16!]</text>

  <!-- Lower track: Spectral Operator -->
  <rect x="276" y="144" width="258" height="114" rx="7" fill="#ffffff" stroke="#c4b5fd"/>
  <text x="405" y="160" text-anchor="middle" font-size="9.6" font-weight="800" fill="#5b21b6">L=2 Modal Spectral Layers + Residual Channel</text>
  <text x="286" y="177" font-size="9.0" fill="#334155">• Retained N_φ modes (≥90% mass): P_C = Σ φ_mφ_mᵀM</text>
  <text x="286" y="192" font-size="9.0" fill="#334155">• Dimensionless ν = ω/ω_m → 4 Raised-Cosine Bands</text>
  <text x="286" y="207" font-size="9.0" fill="#334155">  (Σχ_b + χ_id ≡ 1.000000, Gate G21)</text>
  <text x="286" y="222" font-size="9.0" fill="#334155">• Continuous kernel R_θ(ψ_m, ν) cached on 64 ν-grid</text>
  <text x="286" y="237" font-size="9.0" fill="#334155">• Orthogonal (I−P) residual channel + Graph Conv</text>
  <text x="286" y="251" font-size="8.9" font-weight="700" fill="#6d28d9">Prop. 1: Perm + Sign + SO(2) err = 7.5×10⁻⁸ (G19)</text>

  <!-- Gated Fusion -->
  <rect x="276" y="266" width="258" height="34" rx="7" fill="#ecfdf5" stroke="#059669"/>
  <text x="405" y="287" text-anchor="middle" font-size="9.5" font-weight="800" fill="#065f46">u_raw = u_lin + tanh(||z||₁/z_ref)·w_θ  (z=0 ⇒ w≡0!)</text>

  <!-- Stage 3: Member GSM-PICNN Hysteresis -->
  <rect x="572" y="54" width="262" height="256" rx="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
  <rect x="572" y="54" width="262" height="26" rx="10" fill="#b45309"/>
  <text x="703" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">3. Member GSM Multi-Surface PICNN</text>
  <text x="584" y="100" font-size="9.5" font-weight="700" fill="#92400e">Per-Member End State z_e = (κ^p_e, β_e)</text>
  <text x="584" y="117" font-size="9.1" fill="#334155">• Chord rotation κ(t) = B_e u(t)</text>
  <text x="584" y="132" font-size="9.1" fill="#334155">• Yield margin (Amend. 1 + R2 fix #1):</text>
  <text x="584" y="147" font-size="9.0" fill="#0f172a">  g_e = √(ŝ_e²+δ₀²) − √(Y_0²+δ₀²) + c_eᵀY_β</text>
  <text x="584" y="162" font-size="9.1" fill="#334155">• Positive-part overstress r_e = (g_e)⁺</text>
  <text x="584" y="177" font-size="9.1" fill="#334155">  (IDENTICALLY 0 inside elastic domain!)</text>
  <text x="584" y="193" font-size="9.1" fill="#334155">• All-non-neg Softplus PICNN Φ̃*(r; h_e)</text>
  <text x="584" y="208" font-size="9.1" fill="#334155">  Mixed-partial Lemma ⇒ ∇_r Φ̃*(r) ≥ 0</text>
  <text x="584" y="223" font-size="9.1" fill="#334155">• Unconstrained F^h(β) with (F^h)'(0)=0</text>
  <text x="584" y="238" font-size="9.1" fill="#334155">  admits BOTH softening &amp; hardening (Am. 2)</text>
  <rect x="583" y="250" width="240" height="48" rx="6" fill="#fef3c7" stroke="#f59e0b"/>
  <text x="703" y="266" text-anchor="middle" font-size="9.2" font-weight="800" fill="#78350f">Exact Discrete 2nd Law (G17)</text>
  <text x="703" y="281" text-anchor="middle" font-size="9.0" fill="#78350f">D = Σ λ_e(Y_{0,e}+r_e) ≥ 0 (sign-agnostic!)</text>
  <text x="703" y="294" text-anchor="middle" font-size="8.6" fill="#92400e">Midpoint semi-implicit Euler on decimated grid</text>

  <!-- Stage 4: Energy Projection + Online Indicator -->
  <rect x="858" y="54" width="238" height="256" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
  <rect x="858" y="54" width="238" height="26" rx="10" fill="#047857"/>
  <text x="977" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">4. Energy Projection &amp; Fallback</text>

  <rect x="870" y="90" width="214" height="96" rx="7" fill="#ffffff" stroke="#6ee7b7"/>
  <text x="977" y="106" text-anchor="middle" font-size="9.5" font-weight="800" fill="#065f46">Citardauq Energy Projection (Eq. 22)</text>
  <text x="879" y="122" font-size="8.9" fill="#334155">g(t) = E_I − E_K − E_S − E_D − E_H − E_G</text>
  <text x="879" y="137" font-size="8.9" fill="#334155">• Exact 1D quadratic root along ∇g_k⁻</text>
  <text x="879" y="152" font-size="8.9" fill="#334155">• Guarantees contraction ρ_k &lt; 1 (G18)</text>
  <text x="879" y="167" font-size="8.9" fill="#b91c1c">• Disabled post-collapse (Amend. 4)</text>
  <text x="879" y="180" font-size="8.8" fill="#047857">• Equilibrium residual drift f_s(u_res)=0</text>

  <rect x="870" y="196" width="214" height="104" rx="7" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="977" y="212" text-anchor="middle" font-size="9.5" font-weight="800" fill="#991b1b">Pre-Proj. Indicator η (Eqs. 24–25)</text>
  <text x="879" y="228" font-size="8.9" fill="#334155">η = γ₁ r_norm^raw + γ₂ g_norm^raw + γ₃ d_M</text>
  <text x="879" y="243" font-size="8.9" fill="#334155">• 4th-order FD EOM residual (0 Gibbs!)</text>
  <text x="879" y="258" font-size="8.9" fill="#334155">• Split-conformal 8-knot Q̂_{0.9}(η)</text>
  <text x="879" y="274" font-size="8.9" font-weight="700" fill="#991b1b">If Q̂(η) &gt; e_tol OR d_M &gt; 2.5:</text>
  <text x="879" y="289" font-size="8.9" font-weight="700" fill="#991b1b">→ Tier-A NLTHA/FEM Fallback (p_i=1)</text>

  <!-- Picard Loop Arrow between Stage 2 and Stage 3 -->
  <path d="M 548 168 L 570 168" fill="none" stroke="#6d28d9" stroke-width="2.1" marker-end="url(#a4-p)"/>
  <path d="M 650 310 L 650 344 L 405 344 L 405 312" fill="none" stroke="#b45309" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#a4-r)"/>
  <rect x="432" y="332" width="194" height="22" rx="5" fill="#fffbeb" stroke="#f59e0b"/>
  <text x="529" y="347" text-anchor="middle" font-size="9.2" font-weight="700" fill="#92400e">Picard Loop: r_in = f_inel(z) − K_G u</text>

  <!-- Forward Arrows -->
  <line x1="238" y1="182" x2="260" y2="182" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#a4-b)"/>
  <line x1="834" y1="182" x2="856" y2="182" stroke="#047857" stroke-width="2.2" marker-end="url(#a4-g)"/>

  <!-- Bottom 4-Amendment Summary Banner -->
  <rect x="24" y="370" width="1072" height="98" rx="9" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.3"/>
  <text x="40" y="390" font-size="10.4" font-weight="800" fill="#0f172a">Four Mathematical Amendments Co-Designed with Claude (xhigh) to Make SeisGNO Tail-Risk Ready for EQ-JEPA:</text>
  <text x="40" y="408" font-size="9.3" fill="#334155"><tspan font-weight="700" fill="#1d4ed8">Amend. 1 (Hard Elastic Domain):</tspan> Multi-surface GSM yield margin r_e=(g_e)⁺ + mixed-partial PICNN Lemma ⇒ exact z≡0 elastically (eliminates Kelvin–Voigt dashpot leakage, Gate G16).</text>
  <text x="40" y="424" font-size="9.3" fill="#334155"><tspan font-weight="700" fill="#b45309">Amend. 2 (Unconstrained Softening):</tspan> Non-convex F^h(β) with (F^h)'(0)=0 admits negative post-yield slope α&lt;0 while preserving sign-agnostic dissipation D ≥ Σλ_e(Y_0+r_e) ≥ 0 (Gate G17).</text>
  <text x="40" y="440" font-size="9.3" fill="#334155"><tspan font-weight="700" fill="#6d28d9">Amend. 3 (P-Δ Geometric Stiffness):</tspan> Exact gravity stiffness K_G in EOM &amp; tangent-stiffness collapse criterion λ_min(∂f_s/∂u − K_G) &lt; 0 captures dynamic sidesway instability.</text>
  <text x="40" y="456" font-size="9.3" fill="#334155"><tspan font-weight="700" fill="#047857">Amend. 4 (Collapse-Safe Projection):</tspan> Energy gap includes E_G = −½uᵀK_G u, uses exact Citardauq root (ρ_k&lt;1), and automatically disables projection post-collapse so collapse is never suppressed.</text>
</svg>"""

    # DRAWING 5: L4 4-Level DM-AMIS + SeisGNO Tier-A/B/C Unbiased MFIS Geometry
    svg_l4 = """<svg viewBox="0 0 1120 420" class="tech-svg" role="img" aria-label="L4 DM-AMIS and SeisGNO Tier-A/B/C MFIS Geometry">
  <defs>
    <marker id="a5-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#047857"/></marker>
    <marker id="a5-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#dc2626"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="404" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 5 — L4 Importance Sampling Geometry (q*_CVaR ≠ q_disagg), Cornuet DM-AMIS &amp; SeisGNO Tier-A/B/C Unbiased MFIS</text>

  <!-- Left Panel: 2D (epsilon, z_gm) Failure-Surface Geometry -->
  <rect x="26" y="54" width="470" height="342" rx="10" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="261" y="76" text-anchor="middle" font-size="11.2" font-weight="800" fill="#0f172a">(a) Why H-JEPA Tail Proposal q*_CVaR Beats Scalar Disagg IS</text>

  <!-- Coordinate Axes -->
  <line x1="74" y1="336" x2="466" y2="336" stroke="#334155" stroke-width="1.5" marker-end="url(#a5-g)"/>
  <line x1="74" y1="336" x2="74" y2="96" stroke="#334155" stroke-width="1.5" marker-end="url(#a5-g)"/>
  <text x="270" y="358" text-anchor="middle" font-size="10" font-weight="700" fill="#334155">Amplitude Residual ε (AvgSa)</text>
  <text x="42" y="216" text-anchor="middle" font-size="10" font-weight="700" fill="#334155" transform="rotate(-90 42 216)">Spectral Shape Latent z_gm (Long-Period)</text>

  <!-- Prior p(eps, z_gm) contour at origin -->
  <circle cx="150" cy="260" r="52" fill="#e2e8f0" fill-opacity="0.55" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,3"/>
  <circle cx="150" cy="260" r="24" fill="#cbd5e1" fill-opacity="0.6" stroke="#475569" stroke-width="1.1"/>
  <text x="150" y="264" text-anchor="middle" font-size="9.2" font-weight="700" fill="#334155">Prior p</text>
  <text x="150" y="324" text-anchor="middle" font-size="8.6" fill="#64748b">Crude MC wastes 99% draws here</text>

  <!-- Collapse-Onset Region Y > VaR_0.99 (diagonal ridge!) -->
  <path d="M 240 96 C 270 160, 325 220, 466 266 L 466 96 Z" fill="#fee2e2" fill-opacity="0.65" stroke="#dc2626" stroke-width="2.0"/>
  <text x="386" y="132" text-anchor="middle" font-size="10" font-weight="800" fill="#991b1b">Collapse &amp; Tail Region</text>
  <text x="386" y="148" text-anchor="middle" font-size="9.2" fill="#b91c1c">Y &gt; VaR_0.99 (Period Elongation!)</text>

  <!-- Scalar Disaggregation IS (only shifts along ε axis!) -->
  <ellipse cx="322" cy="260" rx="58" ry="30" fill="#fef3c7" fill-opacity="0.72" stroke="#d97706" stroke-width="1.8"/>
  <text x="322" y="257" text-anchor="middle" font-size="9.4" font-weight="800" fill="#92400e">Scalar Disagg q_disagg</text>
  <text x="322" y="271" text-anchor="middle" font-size="8.4" fill="#b45309">Tilts ε only (misses z_gm ridge!)</text>

  <!-- H-JEPA Joint Proposal q*_CVaR aligned along the failure contour! -->
  <ellipse cx="326" cy="176" rx="74" ry="32" transform="rotate(-32 326 176)" fill="#d1fae5" fill-opacity="0.78" stroke="#047857" stroke-width="2.2"/>
  <text x="320" y="176" text-anchor="middle" font-size="9.6" font-weight="800" fill="#064e3b">H-JEPA DM-AMIS q*_CVaR</text>
  <text x="326" y="191" text-anchor="middle" font-size="8.5" fill="#047857">Tilts (θ_ep, c, M, ε, z_gm) jointly!</text>

  <text x="261" y="382" text-anchor="middle" font-size="9.2" font-weight="700" fill="#047857">Exact Cornuet DM Weight: w_i = T / Σ_t ρ_t(ω_i) ≤ W_max = 331.7 (G11' Certified)</text>

  <!-- Right Panel: 3-Tier SeisGNO-to-MFIS Unbiased Coupling -->
  <rect x="520" y="54" width="574" height="342" rx="10" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="807" y="76" text-anchor="middle" font-size="11.2" font-weight="800" fill="#0f172a">(b) 3-Tier SeisGNO ↔ NLTHA/FEM Unbiased MFIS Coupling (Gate G22)</text>

  <!-- Input batch -->
  <rect x="542" y="92" width="530" height="38" rx="7" fill="#eff6ff" stroke="#2563eb"/>
  <text x="807" y="110" text-anchor="middle" font-size="9.8" font-weight="800" fill="#1e3a8a">DM-AMIS Scenario Draw ω_i → Fast SeisGNO Evaluation: (Y_SG,i,  η_i,  Q̂_{0.9}(η_i),  d_{M,i})</text>
  <text x="807" y="123" text-anchor="middle" font-size="8.7" fill="#475569">All quantities strictly F-measurable BEFORE drawing Bernoulli query ξ_i</text>

  <!-- Tier A branch -->
  <rect x="542" y="152" width="248" height="106" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
  <text x="666" y="172" text-anchor="middle" font-size="10.2" font-weight="800" fill="#991b1b">Tier A · Deterministic Fallback</text>
  <text x="554" y="191" font-size="9.1" fill="#334155">Trigger: Q̂(η_i) &gt; e_tol  OR  d_M &gt; 2.5</text>
  <text x="554" y="207" font-size="9.2" font-weight="700" fill="#b91c1c">Set p_i = 1,  ξ_i = 1  (Always run FEM)</text>
  <text x="554" y="223" font-size="9.0" fill="#334155">• Zero surrogate bias in hard/OOD zone</text>
  <text x="554" y="238" font-size="9.0" fill="#047857">• Adds ZERO Horvitz–Thompson variance</text>
  <text x="554" y="251" font-size="8.8" fill="#047857">  since (1 − p_i) / p_i = 0!</text>

  <!-- Tier B branch -->
  <rect x="824" y="152" width="248" height="106" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="948" y="172" text-anchor="middle" font-size="10.2" font-weight="800" fill="#065f46">Tier B · Randomized Unbiasing</text>
  <text x="836" y="191" font-size="9.1" fill="#334155">Trusted zone: Q̂(η_i) ≤ e_tol &amp; d_M ≤ 2.5</text>
  <text x="836" y="207" font-size="9.2" font-weight="700" fill="#047857">Draw ξ_i ~ Bern(π_i),  π_i &gt; 0 strictly!</text>
  <text x="836" y="223" font-size="9.0" fill="#334155">• Neyman weight π_i ∝ w_i · Q̂(η_i)</text>
  <text x="836" y="238" font-size="9.0" fill="#334155">• A24 floor: π_i ≥ g_LF,i / L_max (4.0)</text>
  <text x="836" y="251" font-size="8.8" fill="#065f46">• Eliminates −14.5% det.-only bias!</text>

  <!-- Arrows down to estimator + Tier C -->
  <line x1="666" y1="130" x2="666" y2="150" stroke="#dc2626" stroke-width="1.8" marker-end="url(#a5-r)"/>
  <line x1="948" y1="130" x2="948" y2="150" stroke="#047857" stroke-width="1.8" marker-end="url(#a5-g)"/>
  <line x1="666" y1="258" x2="755" y2="286" stroke="#dc2626" stroke-width="1.8" marker-end="url(#a5-r)"/>
  <line x1="948" y1="258" x2="860" y2="286" stroke="#047857" stroke-width="1.8" marker-end="url(#a5-g)"/>

  <!-- Combined Estimator + Tier C Box -->
  <rect x="542" y="288" width="530" height="94" rx="8" fill="#f8fafc" stroke="#0f172a" stroke-width="1.6"/>
  <text x="807" y="307" text-anchor="middle" font-size="10.2" font-weight="800" fill="#0f172a">Unbiased MFIS Control-Variate Estimator + Tier-C Deterministic Error Envelope</text>
  <text x="556" y="325" font-size="9.2" fill="#0f172a">• Canonical Unbiased:  ĉ_raw = v̂ + [(1−α)Σw_i]⁻¹ Σ w_i [g_SG,i + (ξ_i/p_i)(g_FEM,i − g_SG,i)]</text>
  <text x="556" y="341" font-size="9.2" fill="#047857">• Projected Companion: ĉ_proj = clip(ĉ_raw, v̂, 1.0)  (cannot increase MSE) + Bootstrap re-estimates v̂_b (A25)</text>
  <text x="556" y="357" font-size="9.2" fill="#6d28d9">• Tier-C Calibrated Bracket:  [CVaR⁻, CVaR⁺] using ±Q̂_{0.9}(η_i) on non-queried draws (ξ_i=0)</text>
  <text x="556" y="373" font-size="9.1" font-weight="700" fill="#1d4ed8">• Exact O(n log n) Step-CDF VaR + Fissler–Ziegel Joint Proper Score S_FZ(v̂, ĉ) (A26, I3)</text>
</svg>"""

    # DRAWING 6: L5 Two-Timescale POMDP-MPC, VoI Tree, Exact MCKP DP & O(|E|) Graph Retrofit
    svg_l5 = """<svg viewBox="0 0 1120 420" class="tech-svg" role="img" aria-label="L5 POMDP-MPC, VoI Tree, MCKP DP and Graph Retrofit">
  <defs>
    <marker id="a6-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#b45309"/></marker>
    <marker id="a6-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#1d4ed8"/></marker>
    <marker id="a6-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#047857"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="404" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 6 — L5 Two-Timescale POMDP-MPC: CRN Particle Belief, 17-Pt Preposterior VoI, Exact MCKP DP &amp; O(|E|) Graph Retrofit</text>

  <!-- Panel A: CRN-Safe Particle Belief + Window Risk -->
  <rect x="24" y="54" width="290" height="342" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
  <rect x="24" y="54" width="290" height="26" rx="10" fill="#1d4ed8"/>
  <text x="169" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">1. CRN-Safe Particle Belief &amp; Window CVaR</text>
  <text x="38" y="102" font-size="9.6" font-weight="700" fill="#1e3a8a">Hidden Structural State θ_a(t)</text>
  <text x="38" y="119" font-size="9.2" fill="#334155">• K particles {(η_k, α_pv,k, D_k, ω_k)}</text>
  <text x="38" y="135" font-size="9.2" fill="#334155">• A31 CRN-Safe copy() via independent</text>
  <text x="38" y="149" font-size="9.2" fill="#334155">  SeedSequence (zero RNG bleed!)</text>
  <text x="38" y="165" font-size="9.2" fill="#334155">• A35 Single Park–Ang damage transition</text>
  <text x="38" y="181" font-size="9.2" fill="#334155">• Observation update via SHM/NDT or</text>
  <text x="38" y="195" font-size="9.2" fill="#334155">  visual crack width (truncated N_{[0,1]})</text>

  <rect x="38" y="212" width="262" height="168" rx="8" fill="#ffffff" stroke="#93c5fd"/>
  <text x="169" y="230" text-anchor="middle" font-size="9.6" font-weight="800" fill="#1d4ed8">Compound Window-Max Tail Risk</text>
  <text x="48" y="249" font-size="9.1" fill="#0f172a">F_W^NB(y) = [1 + Λ·P(Y&gt;y) / r]^{−r}</text>
  <text x="48" y="266" font-size="9.0" fill="#b91c1c">A29 Non-Degeneracy Box:</text>
  <text x="48" y="280" font-size="9.0" font-weight="700" fill="#991b1b">VaR_0.99(W) &gt; 0 ⇔ Λ·P(Y&gt;0) &gt; 0.01005</text>
  <text x="48" y="298" font-size="9.0" fill="#334155">A30 Comonotone-vs-i.i.d. Bracket:</text>
  <text x="48" y="312" font-size="8.9" fill="#0f172a">CVaR(W_como) ≤ CVaR(W) ≤ CVaR(W_iid)</text>
  <text x="48" y="330" font-size="9.0" fill="#334155">A32 Both Risk Functionals Reported:</text>
  <text x="48" y="344" font-size="8.9" fill="#047857">CVaR_pred(E_b[P])  &amp;  E_b[CVaR(Y|θ)]</text>
  <text x="48" y="364" font-size="8.8" fill="#475569">Exact particle expectation at fid=0 (no Jensen bias)</text>

  <!-- Panel B: Exact 17-Pt Mixture Two-Stage VoI Tree -->
  <rect x="336" y="54" width="368" height="342" rx="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.6"/>
  <rect x="336" y="54" width="368" height="26" rx="10" fill="#b45309"/>
  <text x="520" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">2. Exact 17-Pt Preposterior Signed VoI Tree (A33+A34)</text>

  <!-- Decision Tree SVG -->
  <!-- Root decision square -->
  <rect x="356" y="138" width="24" height="24" rx="3" fill="#b45309"/>
  <text x="368" y="154" text-anchor="middle" font-size="10" font-weight="800" fill="#ffffff">D₀</text>
  <!-- Branch 1: Act Now without inspection -->
  <line x1="380" y1="145" x2="466" y2="110" stroke="#475569" stroke-width="1.6" marker-end="url(#a6-a)"/>
  <rect x="468" y="92" width="218" height="36" rx="6" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="577" y="107" text-anchor="middle" font-size="9.1" font-weight="700" fill="#334155">No Inspection: min_{a ∈ A_phys} J(b, a)</text>
  <text x="577" y="121" text-anchor="middle" font-size="8.5" fill="#64748b">Actions: {noop, close, brace, retrofit}</text>

  <!-- Branch 2: Inspect -> Chance node o -->
  <line x1="380" y1="156" x2="440" y2="196" stroke="#b45309" stroke-width="1.8" marker-end="url(#a6-a)"/>
  <circle cx="452" cy="202" r="14" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="452" y="206" text-anchor="middle" font-size="9.5" font-weight="800" fill="#92400e">o_m</text>
  <text x="414" y="198" font-size="8.4" font-weight="700" fill="#b45309">SHM</text>

  <!-- 3 schematic outcome branches representing 17-pt quadrature -->
  <line x1="466" y1="196" x2="516" y2="164" stroke="#047857" stroke-width="1.4" marker-end="url(#a6-g)"/>
  <line x1="466" y1="202" x2="516" y2="202" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#a6-b)"/>
  <line x1="466" y1="208" x2="516" y2="240" stroke="#dc2626" stroke-width="1.4" marker-end="url(#a6-a)"/>

  <rect x="518" y="148" width="168" height="28" rx="5" fill="#ecfdf5" stroke="#10b981"/>
  <text x="602" y="165" text-anchor="middle" font-size="8.7" fill="#065f46">o low → b_{o1} → a*=noop</text>
  <rect x="518" y="188" width="168" height="28" rx="5" fill="#eff6ff" stroke="#3b82f6"/>
  <text x="602" y="205" text-anchor="middle" font-size="8.7" fill="#1e3a8a">o mid → b_{o9} → a*=brace</text>
  <rect x="518" y="228" width="168" height="28" rx="5" fill="#fef2f2" stroke="#ef4444"/>
  <text x="602" y="245" text-anchor="middle" font-size="8.7" fill="#991b1b">o high → b_{o17} → a*=close</text>

  <!-- Theorem callout inside Panel B -->
  <rect x="350" y="268" width="340" height="114" rx="8" fill="#ffffff" stroke="#fcd34d"/>
  <text x="520" y="286" text-anchor="middle" font-size="9.5" font-weight="800" fill="#92400e">Why Signed Gross VoI Can Be Negative (A33 Theorem)</text>
  <text x="360" y="303" font-size="8.9" fill="#334155">Classical VoI ≥ 0 requires J(b,a) LINEAR in belief b.</text>
  <text x="360" y="318" font-size="8.9" fill="#334155">Here J(b,a) = cost + E[W] + λ·[(CVaR_α(b)−c_cap)⁺]²</text>
  <text x="360" y="333" font-size="8.9" fill="#334155">is CONVEX/non-linear in b → Jensen gap can make</text>
  <text x="360" y="348" font-size="8.9" fill="#92400e">E_o[min_a J(b_o,a)] &gt; min_a J(b,a) when switch_prob=0!</text>
  <text x="360" y="366" font-size="8.9" font-weight="700" fill="#047857">Fix: Report SIGNED gross_voi + exact 17-pt mixture (A34)</text>

  <!-- Panel C: Exact MCKP DP Portfolio + O(|E|) Graph Retrofit -->
  <rect x="726" y="54" width="370" height="162" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <rect x="726" y="54" width="370" height="26" rx="10" fill="#047857"/>
  <text x="911" y="71" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">3. Exact MCKP DP Portfolio Allocator (10 Sites, A36)</text>
  <text x="740" y="100" font-size="9.2" fill="#064e3b">Replaces oscillating subgradient dual ascent with exact DP:</text>
  <text x="740" y="117" font-size="9.2" font-weight="700" fill="#0f172a">DP[s][b] = max_{a∈A_s, c(a)≤b} { DP[s−1][b−c(a)] + G_s(a) }</text>
  <text x="740" y="136" font-size="9.0" fill="#334155">• Zero duality gap across discrete costs {0, 0.004, 0.012, 0.055, 0.18}</text>
  <text x="740" y="152" font-size="9.0" fill="#334155">• Heterogeneous topologies (3S–12S frame graphs per site)</text>
  <text x="740" y="168" font-size="9.0" fill="#334155">• Ridgecrest M6.4 verification: allocates budget strictly to</text>
  <text x="740" y="182" font-size="9.0" fill="#047857">  high-hazard Ridgecrest &amp; China Lake (spend 0.016 ≤ 0.085)</text>
  <text x="740" y="200" font-size="8.8" fill="#475569">Runtime: &lt; 1 ms for 10 sites × 6 actions × 1000 budget ticks</text>

  <rect x="726" y="230" width="370" height="166" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.7"/>
  <rect x="726" y="230" width="370" height="26" rx="10" fill="#6d28d9"/>
  <text x="911" y="247" text-anchor="middle" font-size="10.6" font-weight="800" fill="#ffffff">4. O(|E|) Analytic Graph-Retrofit Designer (§3.3c)</text>
  <text x="740" y="276" font-size="9.2" fill="#4c1d95">Avoids O(2^|E|) combinatorial MPC rollouts via 3 exact theorems:</text>
  <text x="740" y="296" font-size="9.1" fill="#0f172a">1. Eigenvalue:  ∂ω₁² / ∂ln(EI_e) = φ₁ᵀ (B_eᵀ k_e B_e) φ₁</text>
  <text x="740" y="314" font-size="9.1" fill="#0f172a">2. Danskin:  ∂λ_y / ∂M_{y,e} concentrates on binding member(s)</text>
  <text x="740" y="332" font-size="9.1" fill="#0f172a">3. Envelope:  ∂CVaR_α / ∂θ_e = E[ ∂Y / ∂θ_e | Y &gt; VaR_α ]</text>
  <text x="740" y="352" font-size="9.0" fill="#334155">→ Ranks every beam/column jacket or shear wall in one O(|E|) pass!</text>
  <text x="740" y="370" font-size="9.0" font-weight="700" fill="#6d28d9">→ Unlocks local visual crack VoI vs. global SHM modal-frequency VoI</text>
  <text x="740" y="384" font-size="8.7" fill="#475569">Strictly preserves I1 (edits graph G &amp; θ_a only; never touches L0)</text>

  <!-- Inter-panel arrows -->
  <line x1="314" y1="204" x2="334" y2="204" stroke="#1d4ed8" stroke-width="2" marker-end="url(#a6-b)"/>
  <line x1="704" y1="150" x2="724" y2="150" stroke="#047857" stroke-width="2" marker-end="url(#a6-g)"/>
  <line x1="704" y1="304" x2="724" y2="304" stroke="#6d28d9" stroke-width="2" marker-end="url(#a6-b)"/>
</svg>"""

    # DRAWING 0A: Point Processes Explained Visually (Poisson vs Hawkes/ETAS, Declustering, NB, Thinning)
    svg_pp_primer = """<svg viewBox="0 0 1120 430" class="tech-svg" role="img" aria-label="Visual Primer on Temporal and Spatio-Temporal Point Processes">
  <defs>
    <marker id="ap-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#1d4ed8"/></marker>
    <marker id="ap-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#dc2626"/></marker>
    <marker id="ap-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#047857"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="414" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 0A — Point Processes From Scratch: Poisson vs. Self-Exciting Hawkes/ETAS, Overdispersion &amp; Thinning</text>

  <!-- Panel 1: Homogeneous Poisson Process -->
  <rect x="24" y="52" width="522" height="162" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5"/>
  <rect x="24" y="52" width="522" height="25" rx="10" fill="#eff6ff"/>
  <text x="285" y="69" text-anchor="middle" font-size="10.6" font-weight="800" fill="#1e3a8a">(a) Homogeneous Poisson Process (Memoryless — Declustering World)</text>
  <!-- Axes -->
  <line x1="56" y1="154" x2="522" y2="154" stroke="#475569" stroke-width="1.4" marker-end="url(#ap-b)"/>
  <line x1="56" y1="154" x2="56" y2="88" stroke="#475569" stroke-width="1.4" marker-end="url(#ap-b)"/>
  <text x="42" y="124" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1d4ed8" transform="rotate(-90 42 124)">Rate λ(t)</text>
  <!-- Flat intensity line -->
  <line x1="56" y1="126" x2="510" y2="126" stroke="#2563eb" stroke-width="2.4"/>
  <text x="498" y="118" text-anchor="end" font-size="9.2" font-weight="700" fill="#2563eb">Constant λ(t) = μ_bg</text>
  <!-- Independent event stems -->
  <g stroke="#0f172a" stroke-width="1.8">
    <line x1="108" y1="154" x2="108" y2="137"/><line x1="192" y1="154" x2="192" y2="132"/>
    <line x1="274" y1="154" x2="274" y2="140"/><line x1="358" y1="154" x2="358" y2="134"/>
    <line x1="452" y1="154" x2="452" y2="138"/>
  </g>
  <g fill="#2563eb"><circle cx="108" cy="137" r="3.4"/><circle cx="192" cy="132" r="3.4"/><circle cx="274" cy="140" r="3.4"/><circle cx="358" cy="134" r="3.4"/><circle cx="452" cy="138" r="3.4"/></g>
  <text x="285" y="176" text-anchor="middle" font-size="9.2" fill="#334155">Events occur at random times t_i independently (past quakes NEVER trigger new ones).</text>
  <text x="285" y="193" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1e40af">Count N ~ Poisson(Λ)  ⇒  Var(N) = Mean(N)  ⇒  Fano Dispersion = 1.00 (CA declustered: 1.02)</text>

  <!-- Panel 2: Self-Exciting Hawkes / ETAS Process -->
  <rect x="24" y="226" width="522" height="178" rx="10" fill="#ffffff" stroke="#fca5a5" stroke-width="1.6"/>
  <rect x="24" y="226" width="522" height="25" rx="10" fill="#fef2f2"/>
  <text x="285" y="243" text-anchor="middle" font-size="10.6" font-weight="800" fill="#991b1b">(b) Self-Exciting Hawkes / ETAS Process (Real Raw Seismicity — EQ-JEPA L0)</text>
  <!-- Axes -->
  <line x1="56" y1="340" x2="522" y2="340" stroke="#475569" stroke-width="1.4" marker-end="url(#ap-r)"/>
  <line x1="56" y1="340" x2="56" y2="262" stroke="#475569" stroke-width="1.4" marker-end="url(#ap-r)"/>
  <text x="42" y="302" text-anchor="middle" font-size="9.5" font-weight="700" fill="#dc2626" transform="rotate(-90 42 302)">λ(t | H_t)</text>
  <!-- Background dashed floor -->
  <line x1="56" y1="328" x2="510" y2="328" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>
  <!-- Self-exciting intensity curve with big M6.4 jump + Omori decay + secondary jumps -->
  <path d="M 56 328 L 130 328 L 132 306 Q 152 325 186 327 L 210 327 L 212 266 Q 230 302 252 312 L 254 282 Q 282 314 316 321 L 318 302 Q 354 323 410 326 L 444 327 L 446 314 Q 472 325 510 327" fill="none" stroke="#dc2626" stroke-width="2.3"/>
  <!-- Event ticks along time axis -->
  <g stroke="#991b1b" stroke-width="1.6">
    <line x1="131" y1="340" x2="131" y2="326"/>
    <line x1="211" y1="340" x2="211" y2="296" stroke-width="2.6"/>
    <line x1="226" y1="340" x2="226" y2="326"/><line x1="238" y1="340" x2="238" y2="328"/>
    <line x1="253" y1="340" x2="253" y2="308" stroke-width="2.1"/>
    <line x1="268" y1="340" x2="268" y2="326"/><line x1="286" y1="340" x2="286" y2="329"/>
    <line x1="317" y1="340" x2="317" y2="320"/><line x1="445" y1="340" x2="445" y2="328"/>
  </g>
  <text x="211" y="264" text-anchor="middle" font-size="8.6" font-weight="800" fill="#dc2626">M6.4 Mainshock!</text>
  <text x="290" y="280" text-anchor="start" font-size="8.5" font-weight="700" fill="#b91c1c">Omori–Utsu 1/(Δt+τ₀)^p decay</text>
  <text x="290" y="292" text-anchor="start" font-size="8.4" fill="#7f1d1d">+ Daughter aftershocks trigger more!</text>
  <text x="285" y="362" text-anchor="middle" font-size="9.2" fill="#334155">Each quake adds a decaying spike K₀·10^(α(M−M_c))/(Δt+τ₀)^p onto background μ_bg.</text>
  <text x="285" y="379" text-anchor="middle" font-size="9.2" font-weight="700" fill="#991b1b">Cascading bursts create huge count swings ⇒ Raw CA Fano Dispersion = 146.7 (+1309% CVaR!)</text>
  <text x="285" y="395" text-anchor="middle" font-size="8.8" fill="#475569">Integral Λ(t,Δ) = ∫_t^{t+Δ} λ(s|H_t) ds = expected count in next Δ days (exact Janossy count mean).</text>

  <!-- Panel 3: Janossy Factorization + Marked Space-Time Cloud -->
  <rect x="568" y="52" width="528" height="162" rx="10" fill="#ffffff" stroke="#a7f3d0" stroke-width="1.5"/>
  <rect x="568" y="52" width="528" height="25" rx="10" fill="#ecfdf5"/>
  <text x="832" y="69" text-anchor="middle" font-size="10.6" font-weight="800" fill="#065f46">(c) Marked Point Process, Janossy Likelihood &amp; Engineering Thinning</text>
  <!-- Mini map box on left -->
  <rect x="584" y="86" width="176" height="114" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <!-- Site & 120km disc -->
  <circle cx="672" cy="142" r="38" fill="#d1fae5" fill-opacity="0.55" stroke="#059669" stroke-width="1.5" stroke-dasharray="4,2"/>
  <rect x="668" y="138" width="8" height="8" fill="#0f172a"/>
  <text x="672" y="158" text-anchor="middle" font-size="7.8" font-weight="700" fill="#064e3b">Site (R≤120km)</text>
  <!-- Scattered earthquakes: gray outside/small, red inside & M>=4.5 -->
  <circle cx="604" cy="108" r="2.5" fill="#94a3b8"/><circle cx="738" cy="112" r="2.8" fill="#94a3b8"/>
  <circle cx="614" cy="178" r="2.3" fill="#94a3b8"/><circle cx="728" cy="176" r="2.5" fill="#94a3b8"/>
  <circle cx="654" cy="126" r="2.2" fill="#94a3b8"/>
  <circle cx="688" cy="124" r="5.0" fill="#dc2626"/><circle cx="656" cy="146" r="4.2" fill="#dc2626"/>
  <text x="672" y="194" text-anchor="middle" font-size="7.8" fill="#475569">Red = thinned (M≥4.5, R≤120km)</text>
  <!-- Right explanation -->
  <text x="774" y="102" font-size="9.5" font-weight="800" fill="#065f46">Each point carries a "Mark" x_i = (lon, lat, depth, M)</text>
  <text x="774" y="120" font-size="9.1" fill="#334155">1. Janossy density splits likelihood cleanly in two:</text>
  <text x="774" y="135" font-size="9.1" font-weight="700" fill="#0f172a">   j_N = N! · P(count = N) · ∏_{i=1}^N f_t(x_i)</text>
  <text x="774" y="151" font-size="8.9" fill="#475569">   (N! accounts for all N! orderings of an unordered set!)</text>
  <text x="774" y="169" font-size="9.1" fill="#334155">2. Thinning discards tiny/distant quakes exactly:</text>
  <text x="774" y="185" font-size="9.1" font-weight="700" fill="#047857">   Λ_eng = Λ_total · p_mag(M≥4.5) · p_spatial(R≤120km)</text>
  <text x="774" y="200" font-size="8.8" fill="#475569">   (Thinned Poisson/NB stays exact with rate Λ_eng!)</text>

  <!-- Panel 4: Why Negative Binomial Beats Poisson (Gamma-Poisson Overdispersion) -->
  <rect x="568" y="226" width="528" height="178" rx="10" fill="#ffffff" stroke="#c4b5fd" stroke-width="1.5"/>
  <rect x="568" y="226" width="528" height="25" rx="10" fill="#f5f3ff"/>
  <text x="832" y="243" text-anchor="middle" font-size="10.6" font-weight="800" fill="#5b21b6">(d) Why Negative Binomial (NegBin) Replaces Poisson for Clustered Counts</text>
  <!-- Schematic bar chart comparing narrow Poisson vs heavy-tailed NegBin -->
  <line x1="598" y1="354" x2="774" y2="354" stroke="#475569" stroke-width="1.3"/>
  <line x1="598" y1="354" x2="598" y2="270" stroke="#475569" stroke-width="1.3"/>
  <!-- Narrow Poisson bell centered around mean=5 -->
  <path d="M 606 352 Q 628 345 642 308 Q 656 276 670 308 Q 684 345 706 352" fill="#bfdbfe" fill-opacity="0.55" stroke="#2563eb" stroke-width="2.0"/>
  <!-- Wide NegBin heavy right tail + zero inflation -->
  <path d="M 602 316 Q 618 302 642 322 Q 688 338 766 351" fill="#ddd6fe" fill-opacity="0.55" stroke="#7c3aed" stroke-width="2.2"/>
  <text x="656" y="274" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1d4ed8">Poisson (too narrow)</text>
  <text x="726" y="328" text-anchor="middle" font-size="8.2" font-weight="700" fill="#6d28d9">NegBin (r=2.1)</text>
  <text x="686" y="370" text-anchor="middle" font-size="8.4" fill="#475569">7-day count N (same mean Λ)</text>
  <!-- Explanation text on right -->
  <text x="790" y="278" font-size="9.3" font-weight="700" fill="#4c1d95">Same mean Λ, vastly different tail!</text>
  <text x="790" y="296" font-size="9.0" fill="#334155">• Poisson locks Var(N) = Λ. When an</text>
  <text x="790" y="310" font-size="9.0" fill="#334155">  unexpected aftershock storm hits,</text>
  <text x="790" y="324" font-size="9.0" fill="#334155">  Poisson calls it "impossible" (p≈0).</text>
  <text x="790" y="342" font-size="9.0" fill="#334155">• NegBin mixes Poisson over a Gamma</text>
  <text x="790" y="356" font-size="9.0" fill="#334155">  random rate multiplier:</text>
  <text x="790" y="372" font-size="9.1" font-weight="700" fill="#6d28d9">  Var(N) = Λ + Λ² / r(z_t)</text>
  <text x="790" y="388" font-size="8.7" fill="#047857">Small r = bursty; r → ∞ = exact Poisson!</text>
</svg>"""

    # DRAWING 0B: Statistical Tests Explained Visually (PIT/KS, CSEP S-test, VaR vs CVaR, GPD k_hat)
    svg_stats_primer = """<svg viewBox="0 0 1120 440" class="tech-svg" role="img" aria-label="Visual Guide to Statistical Calibration and Tail-Risk Tests">
  <defs>
    <marker id="as-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#1d4ed8"/></marker>
    <marker id="as-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#047857"/></marker>
  </defs>
  <rect x="8" y="8" width="1104" height="424" rx="14" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="560" y="34" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a">Drawing 0B — Visual Field Guide to the Four Core Statistical Tests in EQ-JEPA (PIT/KS, CSEP S-Test, VaR vs. CVaR, GPD k̂)</text>

  <!-- Panel 1: Randomized Discrete PIT + KS Test (G01) -->
  <rect x="24" y="52" width="522" height="174" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5"/>
  <rect x="24" y="52" width="522" height="25" rx="10" fill="#eff6ff"/>
  <text x="285" y="69" text-anchor="middle" font-size="10.5" font-weight="800" fill="#1e3a8a">(a) Randomized Discrete PIT &amp; Kolmogorov–Smirnov (KS) Test — Gate G01</text>
  <!-- Left mini-plot: Staircase CDF -->
  <line x1="48" y1="184" x2="188" y2="184" stroke="#475569" stroke-width="1.2"/>
  <line x1="48" y1="184" x2="48" y2="92" stroke="#475569" stroke-width="1.2"/>
  <path d="M 48 184 L 78 184 L 78 156 L 112 156 L 112 122 L 146 122 L 146 102 L 182 102" fill="none" stroke="#1d4ed8" stroke-width="2.1"/>
  <!-- Highlighted jump at N=1 -->
  <rect x="108" y="122" width="8" height="34" fill="#fde047" stroke="#ca8a04" stroke-width="1.2"/>
  <circle cx="112" cy="136" r="3.2" fill="#dc2626"/>
  <text x="118" y="198" text-anchor="middle" font-size="8.2" fill="#334155">Count N (0, 1, 2...)</text>
  <text x="116" y="114" font-size="7.8" font-weight="700" fill="#b45309">Uniform draw</text>
  <text x="116" y="123" font-size="7.8" font-weight="700" fill="#b45309">inside jump!</text>
  <!-- Middle mini-plot: ECDF vs 45-deg line & D_n -->
  <line x1="216" y1="184" x2="328" y2="184" stroke="#475569" stroke-width="1.2"/>
  <line x1="216" y1="184" x2="216" y2="92" stroke="#475569" stroke-width="1.2"/>
  <line x1="216" y1="184" x2="322" y2="96" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <path d="M 216 184 Q 252 162 272 134 Q 294 114 322 96" fill="none" stroke="#059669" stroke-width="2.0"/>
  <line x1="272" y1="134" x2="272" y2="138" stroke="#dc2626" stroke-width="2.2"/>
  <text x="272" y="198" text-anchor="middle" font-size="8.2" fill="#334155">PIT u ∈ [0,1] (KS gap D_n)</text>
  <text x="272" y="92" text-anchor="middle" font-size="8.0" font-weight="700" fill="#047857">Calibrated ≈ diagonal</text>
  <!-- Right bullets -->
  <text x="344" y="102" font-size="9.0" font-weight="700" fill="#1e3a8a">How to Read PIT:</text>
  <text x="344" y="118" font-size="8.6" fill="#334155">• Flat Uniform ⇒ Calibrated!</text>
  <text x="344" y="133" font-size="8.6" fill="#334155">• U-shaped ⇒ Underdispersed</text>
  <text x="344" y="146" font-size="8.6" fill="#475569">  (model too overconfident)</text>
  <text x="344" y="161" font-size="8.6" fill="#334155">• Bell-shaped ⇒ Overdispersed</text>
  <text x="344" y="178" font-size="8.8" font-weight="700" fill="#047857">KS p = 0.309 ≥ 0.05 ⇒ PASS!</text>
  <text x="344" y="193" font-size="8.3" fill="#475569">(Cannot reject exact Uniform[0,1])</text>

  <!-- Panel 2: CSEP One-Sided Spatial S-Test (G05) -->
  <rect x="568" y="52" width="528" height="174" rx="10" fill="#ffffff" stroke="#a7f3d0" stroke-width="1.5"/>
  <rect x="568" y="52" width="528" height="25" rx="10" fill="#ecfdf5"/>
  <text x="832" y="69" text-anchor="middle" font-size="10.5" font-weight="800" fill="#065f46">(b) CSEP One-Sided Spatial S-Test — Gate G05</text>
  <!-- Null histogram curve -->
  <line x1="594" y1="182" x2="846" y2="182" stroke="#475569" stroke-width="1.2"/>
  <path d="M 604 182 Q 642 180 676 146 Q 716 96 756 146 Q 790 180 836 182 Z" fill="#d1fae5" stroke="#059669" stroke-width="1.8"/>
  <!-- Shaded 5% fail tail on left -->
  <path d="M 604 182 Q 642 180 662 162 L 662 182 Z" fill="#fca5a5" stroke="#dc2626" stroke-width="1.2"/>
  <!-- Observed S_obs marker -->
  <line x1="734" y1="98" x2="734" y2="182" stroke="#1d4ed8" stroke-width="2.4" stroke-dasharray="4,2"/>
  <text x="734" y="94" text-anchor="middle" font-size="8.6" font-weight="800" fill="#1d4ed8">Observed S_obs</text>
  <text x="634" y="172" text-anchor="middle" font-size="7.8" font-weight="800" fill="#991b1b">ζ &lt; 0.05</text>
  <text x="634" y="195" text-anchor="middle" font-size="7.8" fill="#991b1b">FAIL (surprise!)</text>
  <text x="756" y="195" text-anchor="middle" font-size="8.2" fill="#065f46">Simulated S_sim null distribution (given N)</text>
  <!-- Right bullets -->
  <text x="862" y="102" font-size="9.0" font-weight="700" fill="#065f46">How CSEP S-Test Works:</text>
  <text x="862" y="118" font-size="8.6" fill="#334155">1. Fix observed count N_obs.</text>
  <text x="862" y="133" font-size="8.6" fill="#334155">2. Simulate 1,000 catalogs from</text>
  <text x="862" y="146" font-size="8.6" fill="#334155">   the model's spatial map.</text>
  <text x="862" y="161" font-size="8.6" fill="#334155">3. Quantile ζ = P(S_sim ≤ S_obs).</text>
  <text x="862" y="178" font-size="8.6" font-weight="700" fill="#047857">i.i.d. null: 58% (misses clusters)</text>
  <text x="862" y="193" font-size="8.6" font-weight="700" fill="#047857">ETAS swarm null: 91.6% PASS!</text>

  <!-- Panel 3: VaR vs CVaR (Tail Average) -->
  <rect x="24" y="240" width="522" height="174" rx="10" fill="#ffffff" stroke="#fcd34d" stroke-width="1.5"/>
  <rect x="24" y="240" width="522" height="25" rx="10" fill="#fffbeb"/>
  <text x="285" y="257" text-anchor="middle" font-size="10.5" font-weight="800" fill="#92400e">(c) Value-at-Risk (VaR_0.99) vs. Conditional VaR (CVaR_0.99) — Invariant I3</text>
  <!-- Right-skewed loss PDF with collapse spike at 1.0 -->
  <line x1="52" y1="376" x2="316" y2="376" stroke="#475569" stroke-width="1.3"/>
  <line x1="52" y1="376" x2="52" y2="282" stroke="#475569" stroke-width="1.3"/>
  <!-- Bulk distribution -->
  <path d="M 52 376 C 68 292, 92 292, 130 348 C 166 370, 212 372, 260 374 L 260 376 Z" fill="#e2e8f0" stroke="#64748b" stroke-width="1.5"/>
  <!-- Worst 1% tail shaded red + collapse atom bar at Y=1.0 -->
  <path d="M 196 368 C 220 371, 248 373, 286 374 L 286 376 L 196 376 Z" fill="#fca5a5" stroke="#dc2626" stroke-width="1.5"/>
  <rect x="288" y="314" width="12" height="62" fill="#dc2626"/>
  <text x="294" y="308" text-anchor="middle" font-size="7.8" font-weight="800" fill="#991b1b">Collapse</text>
  <!-- VaR line and CVaR centroid line -->
  <line x1="196" y1="286" x2="196" y2="376" stroke="#d97706" stroke-width="2.2" stroke-dasharray="4,2"/>
  <text x="196" y="282" text-anchor="middle" font-size="8.4" font-weight="800" fill="#b45309">VaR_0.99 = 0.09</text>
  <line x1="264" y1="302" x2="264" y2="376" stroke="#dc2626" stroke-width="2.4"/>
  <text x="248" y="297" text-anchor="middle" font-size="8.4" font-weight="800" fill="#dc2626">CVaR_0.99 = 0.58</text>
  <text x="184" y="394" text-anchor="middle" font-size="8.4" fill="#334155">Building Fractional Loss Y ∈ [0, 1]  (Shaded red = worst 1%)</text>
  <!-- Right bullets -->
  <text x="334" y="294" font-size="9.0" font-weight="700" fill="#92400e">Why CVaR Beats VaR:</text>
  <text x="334" y="311" font-size="8.6" fill="#334155">• VaR_0.99 = 99th percentile cutoff.</text>
  <text x="334" y="325" font-size="8.6" fill="#475569">  Blind to the collapse spike at 1.0!</text>
  <text x="334" y="341" font-size="8.6" fill="#334155">• CVaR_0.99 = E[Y | Y &gt; VaR_0.99]</text>
  <text x="334" y="355" font-size="8.6" fill="#475569">  (center of mass of the worst 1%).</text>
  <text x="334" y="372" font-size="8.6" font-weight="700" fill="#1d4ed8">• Coherent &amp; convex in portfolio!</text>
  <text x="334" y="388" font-size="8.5" fill="#6d28d9">• Jointly scored with VaR via S_FZ (I3)</text>

  <!-- Panel 4: PSIS GPD Tail Shape k_hat Regimes (G11') -->
  <rect x="568" y="240" width="528" height="174" rx="10" fill="#ffffff" stroke="#c4b5fd" stroke-width="1.5"/>
  <rect x="568" y="240" width="528" height="25" rx="10" fill="#f5f3ff"/>
  <text x="832" y="257" text-anchor="middle" font-size="10.5" font-weight="800" fill="#5b21b6">(d) Importance-Weight Reliability: PSIS Generalized Pareto Shape k̂_ZS — Gate G11'</text>
  <!-- Horizontal color-coded k-hat thermometer bar -->
  <rect x="594" y="294" width="160" height="26" rx="4" fill="#d1fae5" stroke="#059669" stroke-width="1.4"/>
  <rect x="754" y="294" width="110" height="26" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
  <rect x="864" y="294" width="104" height="26" fill="#ffedd5" stroke="#ea580c" stroke-width="1.4"/>
  <rect x="968" y="294" width="106" height="26" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-width="1.4"/>
  <text x="674" y="311" text-anchor="middle" font-size="8.7" font-weight="800" fill="#065f46">k̂ &lt; 0  (Bounded!)</text>
  <text x="809" y="311" text-anchor="middle" font-size="8.5" font-weight="700" fill="#92400e">0 ≤ k̂ &lt; 0.5</text>
  <text x="916" y="311" text-anchor="middle" font-size="8.5" font-weight="700" fill="#9a3412">0.5 ≤ k̂ &lt; 0.7</text>
  <text x="1021" y="311" text-anchor="middle" font-size="8.5" font-weight="800" fill="#991b1b">k̂ ≥ 0.7 (FAIL)</text>
  <!-- Pin showing EQ-JEPA's measured k_hat_ZS = -1.66 -->
  <polygon points="642,292 636,281 648,281" fill="#047857"/>
  <text x="642" y="277" text-anchor="middle" font-size="8.5" font-weight="800" fill="#047857">EQ-JEPA: k̂_ZS = −1.66</text>
  <!-- Regime explanations -->
  <text x="596" y="340" font-size="8.9" fill="#065f46"><tspan font-weight="700">k̂ &lt; 0.5 (Safe Zone):</tspan> Importance weights have finite variance ⇒ Central Limit Theorem &amp; bootstrap CIs are honest!</text>
  <text x="596" y="357" font-size="8.9" fill="#9a3412"><tspan font-weight="700">0.5 ≤ k̂ &lt; 0.7 (Warning):</tspan> Infinite theoretical variance; slow convergence, high Monte Carlo jitter.</text>
  <text x="596" y="374" font-size="8.9" fill="#991b1b"><tspan font-weight="700">k̂ ≥ 0.7 (Broken IS):</tspan> A few extreme weights dominate the sum (ESS collapses); CVaR estimate is untrustworthy.</text>
  <text x="596" y="393" font-size="8.8" font-weight="700" fill="#5b21b6">Because defensive Cornuet DM weights are bounded (w ≤ W_max = 331.7), true k is strictly &lt; 0 (Zhang–Stephens k̂_ZS)!</text>
</svg>"""

    return {
        "pp_primer": svg_pp_primer,
        "stats_primer": svg_stats_primer,
        "arch": svg_arch,
        "l0": svg_l0,
        "l2": svg_l2,
        "seisgno": svg_seisgno,
        "l4": svg_l4,
        "l5": svg_l5,
    }
