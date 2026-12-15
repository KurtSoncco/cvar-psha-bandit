#!/usr/bin/env python3
"""Detailed first-principles pedagogical primer on Point Processes and every statistical test
used in EQ-JEPA + SeisGNO, plus context-pinned Plain-English intuition boxes for Sections 2-6.
"""
from __future__ import annotations

import html


def _test_card(
    num: str,
    title: str,
    gates: str,
    question: str,
    steps_html: str,
    example_html: str,
    verdict_html: str,
    open_default: bool = True,
) -> str:
    op = " open" if open_default else ""
    return (
        f'<details class="explain-card"{op}>'
        f'<summary>'
        f'<span class="explain-num">{html.escape(num)}</span>'
        f'<span class="explain-title">{title}</span>'
        f'<span class="explain-gate">{html.escape(gates)}</span>'
        f'</summary>'
        f'<div class="explain-body">'
        f'<div class="explain-q"><strong>What question does this test answer?</strong> {question}</div>'
        f'<div class="explain-grid">'
        f'<div class="explain-col"><h5>Step-by-Step Intuition &amp; Mechanics</h5>{steps_html}</div>'
        f'<div class="explain-col worked"><h5>Concrete Worked Numerical Example</h5>{example_html}</div>'
        f'</div>'
        f'<div class="explain-verdict"><strong>How to read PASS vs. FAIL:</strong> {verdict_html}</div>'
        f'</div>'
        f'</details>'
    )


def build_primer_section(eq_block_fn, svg_card_fn, eqs: dict, svgs: dict, verif: dict) -> str:
    """Return complete HTML for Section 0: Point Processes & Statistical Tests Explained in Detail."""
    l02 = verif["l0_l2"]
    sg = verif["seisgno"]
    g22 = verif["g22_unbiasedness"]
    l4 = verif["l4_mfis"]
    l5 = verif["l5_mpc"]
    wdiag = l5["window_diag_a29_a30"]

    cards = [
        _test_card(
            "Test 1",
            "Fano Factor (Count Dispersion Ratio) &mdash; Testing Poisson vs. Clustered Bursts",
            "L0 Diagnostic",
            "Do earthquakes arrive independently at a steady rate, or do they arrive in violent clumps (aftershock cascades)?",
            "<p>Count how many earthquakes happen in each non-overlapping 7-day bin over 19 years (<i>N</i><sub>1</sub>, <i>N</i><sub>2</sub>, &hellip;, <i>N<sub>W</sub></i>), then divide the sample variance by the sample mean: <code>Fano = Var(N) / Mean(N)</code>.</p>"
            "<ul>"
            "<li>If events follow a memoryless <strong>Poisson process</strong>, variance equals mean identically, so <code>Fano &approx; 1.0</code>.</li>"
            "<li>If events trigger each other (<strong>Hawkes / ETAS</strong>), quiet weeks have 2 events while a mainshock week has 400 events, exploding the variance so <code>Fano &gg; 1</code> (<strong>overdispersion</strong>).</li>"
            "</ul>",
            "<p>On California ComCat (2006&ndash;2024, 19,152 raw events):</p>"
            "<ul>"
            "<li><strong>Raw catalog</strong>: Mean &approx; 19.3 events/week, Variance &approx; 2,832 &rArr; <strong>Fano = 146.73</strong> (massive clustering!).</li>"
            "<li><strong>Gardner&ndash;Knopoff declustered</strong> (5,491 mainshocks left): Mean &approx; 5.5 events/week, Variance &approx; 5.6 &rArr; <strong>Fano = 1.019</strong> (looks Poisson only because we threw away the aftershocks!).</li>"
            "</ul>",
            "<code>Fano &approx; 1</code> allows a Poisson count model; <code>Fano &gg; 1</code> proves Poisson will severely underestimate burst probabilities and forces a <strong>Negative Binomial</strong> count model with dispersion <i>r</i>(<i>z<sub>t</sub></i>).",
        ),
        _test_card(
            "Test 2",
            "Randomized Discrete PIT + Kolmogorov&ndash;Smirnov (KS) Calibration Test",
            "Gate G01 (L0)",
            "When EQ-JEPA predicts a full probability distribution over next week&rsquo;s earthquake count <i>N</i>, are its error bars honest (neither overconfident nor overly wide)?",
            "<p><strong>Step 1 (Continuous PIT intuition):</strong> If a continuous random variable <i>X</i> truly has CDF <i>F</i>(<i>x</i>), then plugging the actual observation into its predicted CDF gives <i>U</i> = <i>F</i>(<i>X</i>) &sim; Uniform[0, 1]. (Because the probability of landing below the 30th percentile is 30%!)</p>"
            "<p><strong>Step 2 (Why integers need randomization):</strong> Earthquake counts are discrete integers (0, 1, 2, &hellip;), so their CDF <i>F</i>(<i>N</i>) is a <em>staircase</em> with jumps (see Drawing 0B-a). Even for a mathematically perfect model, raw <i>F</i>(<i>N</i>) can only take discrete values and can <em>never</em> be Uniform[0, 1]. The fix is <strong>Randomized PIT</strong>: draw a fresh uniform number <i>U<sub>i</sub></i> &sim; Uniform(0, 1) and place the score randomly inside the vertical step jump: <code>u_i = F(N_i - 1) + U_i * [F(N_i) - F(N_i - 1)]</code>.</p>"
            "<p><strong>Step 3 (KS Test):</strong> Sort all test-window PIT scores <i>u</i><sub>1</sub>, &hellip;, <i>u<sub>n</sub></i> and measure the largest vertical distance <i>D<sub>n</sub></i> between their empirical CDF and the straight 45&deg; Uniform[0, 1] diagonal (Eq. P3). The KS <i>p</i>-value asks: &ldquo;If the model were truly perfect, how often would random sampling produce a gap at least as large as <i>D<sub>n</sub></i>?&rdquo;</p>",
            "<p>Suppose EQ-JEPA predicts <i>N</i> &sim; NegBin(&Lambda; = 3.0, <i>r</i> = 2.0), which gives <i>P</i>(<i>N</i> = 0) = 0.16, <i>P</i>(<i>N</i> = 1) = 0.19, <i>P</i>(<i>N</i> = 2) = 0.17 (so <i>F</i>(0) = 0.16, <i>F</i>(1) = 0.35, <i>F</i>(2) = 0.52). Now suppose <i>N</i><sub>obs</sub> = 1 earthquake actually happens:</p>"
            "<ul>"
            "<li>Naive non-randomized PIT always outputs <code>0.35</code> (creates artificial spikes!).</li>"
            "<li><strong>Randomized PIT</strong> draws uniformly inside <code>[0.16, 0.35]</code>&mdash;say <i>U</i> = 0.5 &rArr; <code>u = 0.255</code>.</li>"
            "<li>Across all prospective 2019&ndash;2024 California windows, EQ-JEPA&rsquo;s OOF NegBin gives <strong>KS <i>p</i> = 0.3087</strong>.</li>"
            "</ul>",
            "<strong>Caution &mdash; opposite to discovery tests!</strong> Here the null hypothesis <i>H</i><sub>0</sub> is &ldquo;the model is perfectly calibrated.&rdquo; So <strong>large <i>p</i> &ge; 0.05 = PASS</strong> (no evidence against calibration), whereas <i>p</i> &lt; 0.01 = FAIL. Diagnostic histogram shapes: <strong>Flat</strong> = calibrated; <strong>U-shaped</strong> (pile-up near 0 and 1) = underdispersed / overconfident (like Poisson!); <strong>Bell/hump-shaped</strong> = overly wide error bars.",
        ),
        _test_card(
            "Test 3",
            "Prospective Log-Likelihood Skill (&ldquo;Nats per Event&rdquo;) &amp; Horvitz&ndash;Thompson Debiasing",
            "Gate G02 / H9 (L0)",
            "Does our Two-Scale H-JEPA assign strictly higher probability to future unseen earthquakes than a classical parametric ETAS/excitation baseline?",
            "<p>We train strictly on past years (2006&ndash;2018) and evaluate strictly on future unseen years (2019&ndash;2024, including Ridgecrest) using the exact Janossy log-likelihood &ell; = log <i>j<sub>N</sub></i> (Eq. 3). Because natural logarithms (base <i>e</i>) are used instead of base 2 (&ldquo;bits&rdquo;), the unit of log-likelihood gain is <strong>nats per event</strong>:</p>"
            "<p><code>Information Gain = (log L_JEPA - log L_baseline) / N_events</code>.</p>"
            "<p>Whenever a massive aftershock burst exceeds the batch cap (<i>N</i> &gt; 64 events), we sample 64 events uniformly without replacement and multiply their log-density sum by the <strong>Horvitz&ndash;Thompson weight <i>N</i>/64</strong> so the gradient stays mathematically unbiased.</p>",
            "<p>How big is a gain in nats per event? Exponentiate it (<i>e</i><sup>gain</sup>) to get the geometric-mean probability ratio per earthquake:</p>"
            "<ul>"
            "<li><code>+0.083 nats/ev</code> (L1 anisotropic fault vs. isotropic) &rArr; <i>e</i><sup>0.083</sup> = <strong>1.087&times; higher likelihood</strong> on every single earthquake!</li>"
            "<li><code>+2.99 nats/ev</code> (H9 checkpoint) &rArr; <i>e</i><sup>2.99</sup> &approx; <strong>19.9&times; higher average probability</strong> per event.</li>"
            "<li><strong>HT subsampling example:</strong> If <i>N</i> = 192 aftershocks occur and we subsample <i>n</i> = 64 whose sum of log-densities is &minus;110, the HT estimator scales it by 192/64 = 3.0 &rArr; &minus;330, whose expectation equals the exact 192-event sum!</li>"
            "</ul>",
            "<strong>Gain &gt; 0.00 nats/ev = PASS</strong> (strictly beats the baseline out-of-sample). Evaluating strictly prospectively guarantees zero time-travel leakage.",
        ),
        _test_card(
            "Test 4",
            "CSEP One-Sided Spatial S-Test (Conditioned on Count <i>N</i>, with Clustered ETAS Null)",
            "Gate G05 / H10 (L1)",
            "Ignoring how many earthquakes occurred, did the real earthquakes land in geographic locations that our spatial forecast map considered plausible?",
            "<p><strong>CSEP</strong> (Collaboratory for the Study of Earthquake Predictability) is the international benchmark standard for testing earthquake forecasts. The <strong>S-test</strong> (&ldquo;Spatial test&rdquo;) isolates spatial accuracy from count accuracy in 4 steps (Eq. P3 &amp; Drawing 0B-b):</p>"
            "<ol>"
            "<li>Compute the observed spatial log-likelihood <i>S</i><sub>obs</sub> = &Sigma;<sub><i>i</i>=1..<i>N</i></sub> ln <i>p&#x0302;</i>(cell<sub><i>i</i></sub>) using the real earthquake locations.</li>"
            "<li><strong>Condition on <i>N</i></strong>: keep the exact observed count <i>N</i>, and simulate <i>M</i> = 1,000 synthetic catalogs of <i>N</i> events from the model&rsquo;s forecast.</li>"
            "<li>Score each simulated catalog the same way to build the null distribution {<i>S</i><sub>sim</sub><sup>(1)</sup>, &hellip;, <i>S</i><sub>sim</sub><sup>(1000)</sup>}.</li>"
            "<li>Compute the left-tail quantile <strong>&zeta; = fraction of simulations with <i>S</i><sub>sim</sub> &le; <i>S</i><sub>obs</sub></strong>.</li>"
            "</ol>"
            "<p><strong>Why one-sided &amp; why Clustered ETAS Null?</strong> If real earthquakes land in <em>higher</em>-probability fault cores than average (&zeta; near 1), the forecast did great&mdash;only a <em>low</em> &zeta; (&lt; 0.05) means real events fell in places the model called &ldquo;impossible.&rdquo; Crucially, if you simulate <i>N</i> <strong>independent</strong> locations when real earthquakes arrive in tight aftershock clusters, the real cluster hits one cell 50 times while independent draws scatter everywhere&mdash;causing a false failure (58.4%). Simulating <strong>clustered ETAS daughter swarms</strong> gives the true null (<strong>91.6% pass</strong>).</p>",
            "<p>Suppose 10 earthquakes happen in a week and your forecast gives them spatial log-likelihood <i>S</i><sub>obs</sub> = &minus;42.0. You run 1,000 clustered ETAS simulations of 10 events from your map and find 340 of them have <i>S</i><sub>sim</sub> &le; &minus;42.0:</p>"
            "<ul>"
            "<li>Quantile score: <strong>&zeta; = 340 / 1,000 = 0.34</strong> &ge; 0.05 &rArr; window <strong>PASSES</strong>!</li>"
            "<li>If instead an unexpected swarm hits a blank spot where your model put <i>p</i> = 10<sup>&minus;6</sup>, then <i>S</i><sub>obs</sub> = &minus;138, only 2/1,000 simulations are worse &rArr; <strong>&zeta; = 0.002 &lt; 0.05</strong> &rArr; <strong>FAIL</strong>.</li>"
            "</ul>",
            "Across test windows, <strong>&ge; 80% of windows with &zeta; &ge; 0.05</strong> (under the clustered ETAS null) AND positive anisotropic gain (&gt; 0 nats/ev) = <strong>PASS (Gate G05: 91.6%)</strong>.",
        ),
        _test_card(
            "Test 5",
            "Epps&ndash;Pulley Characteristic Function Test (SIGReg) &amp; Participation Ratio (PR)",
            "Gate G03 (L0)",
            "Did our self-supervised JEPA neural encoder collapse into outputting a boring constant vector (or a 1D line), or is it using a rich, healthy multi-dimensional latent space?",
            "<p>In any JEPA model, a trivial way to make predictor error ‖<i>P</i>(<i>z<sub>t</sub></i>) &minus; <i>z</i><sub><i>t</i>+&Delta;</sub>‖<sup>2</sup> = 0 is to output <i>z</i> &equiv; constant (&ldquo;representation collapse&rdquo;). We diagnose and prevent this with two statistical tools:</p>"
            "<ul>"
            "<li><strong>Characteristic Function &amp; Epps&ndash;Pulley Test (SIGReg):</strong> The characteristic function &varphi;(<i>s</i>) = E[<i>e<sup>isX</sup></i>] is the Fourier transform of a probability density; for a standard normal &mathcal;N(0, 1), &varphi;(<i>s</i>) = <i>e</i><sup>&minus;<i>s</i><sup>2</sup>/2</sup> uniquely. SIGReg projects the latent batch <i>Z</i> onto <i>K</i> random unit vectors <b>u</b><sub><i>k</i></sub> and penalizes the weighted <i>L</i><sup>2</sup> distance between empirical &varphi;&#x0302;(<i>s</i>) and <i>e</i><sup>&minus;<i>s</i><sup>2</sup>/2</sup> (Eq. 2)&mdash;gently spreading embeddings into an isotropic Gaussian ball.</li>"
            "<li><strong>Participation Ratio (PR):</strong> Compute the eigenvalues &lambda;<sub>1</sub>, &hellip;, &lambda;<sub><i>d</i></sub> of the latent covariance matrix &Sigma;<sub><i>z</i></sub>, then compute <code>PR = (sum &lambda;_j)^2 / sum(&lambda;_j^2)</code>. PR measures the <em>effective number of active independent dimensions</em>!</li>"
            "</ul>",
            "<p>Concrete 4D latent space examples for Participation Ratio:</p>"
            "<ul>"
            "<li><strong>Collapsed to 1 line</strong> (&lambda; = [1, 0, 0, 0]): <code>PR = 1^2 / 1^2 = 1.0</code> (dead representation!).</li>"
            "<li><strong>Perfectly isotropic 4D</strong> (&lambda; = [1, 1, 1, 1]): <code>PR = 4^2 / 4 = 4.0</code> (all 4 axes equally active!).</li>"
            "<li><strong>EQ-JEPA measured</strong> (in <i>z</i><sub>fast</sub> &isin; &Ropf;<sup>64</sup>): <strong>PR = 17.32</strong> independent active seismic dimensions!</li>"
            "</ul>",
            "<strong>PR &ge; 8.0 = PASS (Gate G03)</strong>; PR &lt; 3 warns of latent dimensional collapse.",
        ),
        _test_card(
            "Test 6",
            "Standardized Residual Normality, Baker&ndash;Jayaram Correlation RMSE &amp; Broadband PSA Match",
            "Gates G06, G07, G13 (L2)",
            "Do our synthetic ground-motion spectra match real California earthquakes in amplitude, variability, cross-period covariance, and realized waveform accuracy?",
            "<p>Ground-motion models predict log spectral acceleration ln <i>Sa</i>(<i>T</i>) &sim; &mathcal;N(&mu;(<i>M</i>,<i>R</i>,<i>T</i>), &sigma;<sup>2</sup>(<i>T</i>)) across 40 periods <i>T</i> &isin; [0.02, 5.0 s]. We check three properties:</p>"
            "<ol>"
            "<li><strong>Standardized Residuals (G06):</strong> Compute z-scores <i>z<sub>p</sub></i> = (ln <i>Sa<sub>p</sub></i> &minus; &mu;<sub><i>p</i></sub>)/&sigma;<sub><i>p</i></sub> and check that every period has standard deviation within &plusmn;0.04 of 1.0 (no variance shrinkage!).</li>"
            "<li><strong>Cross-Period Correlation Matrix (G07):</strong> Real earthquakes that shake hard at <i>T</i> = 0.5 s also tend to shake hard at <i>T</i> = 1.0 s (correlation &rho; &approx; 0.72, empirical law of Baker &amp; Jayaram 2008). We compute the 40&times;40 empirical correlation matrix <b>R</b><sub>emp</sub> across 2,000 generated spectra and measure RMSE against <b>R</b><sub>BJ</sub>.</li>"
            "<li><strong>Broadband Waveform Verification (G13):</strong> Take each synthesized accelerogram <i>a<sub>g</sub></i>(<i>t</i>), pass it through an exact 5%-damped SDOF PSA filter across [0.2<i>T</i><sub>1</sub>, 2.0<i>T</i><sub>1</sub>], and check the median absolute log-ratio |ln(<i>Sa</i><sub>realized</sub>/<i>Sa</i><sub>target</sub>)|.</li>"
            "</ol>",
            "<p>Measured L2 verification numbers:</p>"
            "<ul>"
            f"<li><strong>G06</strong>: max |SD(<i>z<sub>p</sub></i>) &minus; 1| = <strong>{l02['g06_max_sd_err']:.4f}</strong> (&lt; 0.04 &rArr; exact marginal dispersion).</li>"
            f"<li><strong>G07</strong>: 40&times;40 correlation RMSE = <strong>{l02['g07_bj_corr_rmse']:.4f}</strong> (&lt; 0.08).</li>"
            f"<li><strong>G13</strong>: median broadband |ln(<i>Sa</i><sub>real</sub>/<i>Sa</i><sub>tgt</sub>)| = <strong>{l02['g13_med_broadband_log_err']:.4f}</strong> (&approx; 7% amplitude parity across the entire structural band, &lt; 0.12).</li>"
            "</ul>",
            "G06 &lt; 0.04, G07 &lt; 0.08, and G13 &lt; 0.12 = <strong>PASS</strong>. Together they guarantee synthetic waveforms carry realistic amplitude, spectral shape, and duration.",
        ),
        _test_card(
            "Test 7",
            "Pinball Quantile Loss &amp; Split-Conformal Prediction (Distribution-Free Error Guarantee)",
            "Gate G20 (L3 SeisGNO)",
            "Without knowing the true FEM solution online, how can SeisGNO guarantee that its error bound Q&#x0302;<sub>0.9</sub>(&eta;) covers the real error at least 90% of the time&mdash;without assuming Gaussian errors?",
            "<p>Two simple, rock-solid statistical tools work together (Eq. P4):</p>"
            "<ol>"
            "<li><strong>Pinball (Check) Loss for Quantile Regression:</strong> Squared error learns the <em>mean</em> (50/50 errors above and below). To learn the <strong>90th percentile</strong> (&tau; = 0.90), pinball loss &rho;<sub>0.9</sub>(<i>e</i> &minus; <i>q</i>) charges <strong>0.9&times;</strong> when true error <i>e</i> exceeds bound <i>q</i>, and only <strong>0.1&times;</strong> when <i>q</i> is safely above <i>e</i>&mdash;a 9:1 penalty ratio whose unique minimizer is the exact 90th quantile!</li>"
            "<li><strong>Split-Conformal Calibration (Finite-Sample Magic):</strong> Split your held-out calibration data into Fit (65%) and Conformal (35%, size <i>n</i><sub>conf</sub>). Fit the monotone 8-knot quantile curve <i>q&#x0302;</i><sub>0.9</sub>(&eta;) on Fit. On the untouched Conformal split, compute multiplicative nonconformity scores <i>s<sub>j</sub></i> = <i>e<sub>j</sub></i> / <i>q&#x0302;</i><sub>0.9</sub>(&eta;<sub><i>j</i></sub>) and pick the &lceil;(<i>n</i><sub>conf</sub>+1)(1&minus;&alpha;)&rceil;-th largest value as multiplier <i>c</i><sub>conf</sub>. By pure <strong>exchangeability</strong> (a ranking symmetry argument requiring ZERO Gaussian assumptions!), any new test point has probability &ge; 1 &minus; &alpha; = 90% of satisfying <i>e</i><sub>new</sub> &le; <i>c</i><sub>conf</sub> <i>q&#x0302;</i><sub>0.9</sub>(&eta;<sub>new</sub>)!</li>"
            "</ol>",
            "<p>Suppose <i>n</i><sub>conf</sub> = 39 calibration frames yield sorted ratios <i>s</i><sub>(1)</sub> &le; &hellip; &le; <i>s</i><sub>(39)</sub>. For 1 &minus; &alpha; = 0.90, we pick rank &lceil;40 &times; 0.90&rceil; = <strong>36th largest score</strong>, say <i>s</i><sub>(36)</sub> = 1.08. Multiplying our quantile curve by 1.08 mathematically guarantees &ge; 90% coverage on future exchangeable draws! In our verification, SeisGNO achieved calibration Pearson <strong><i>r</i> = "
            + f"{sg['cal_stats']['pearson_r_cal']:.3f}"
            + f"</strong> and <strong>{100.0*sg['overall_conformal_coverage']:.0f}% empirical coverage</strong> across 4S&ndash;12S frames.</p>",
            "Calibration Pearson <i>r</i> &ge; 0.70 AND held-out empirical coverage &ge; 90% = <strong>PASS (Gate G20)</strong>.",
        ),
        _test_card(
            "Test 8",
            "Importance Sampling (IS), Girsanov Ratio, ESS, Cornuet DM-AMIS &amp; PSIS Tail Shape k&#x0302;<sub>ZS</sub>",
            "Gates G08, G11' (L2/L4)",
            "How do we estimate a 1-in-100 catastrophic event using only a few hundred samples, and how do we PROVE our re-weighted average hasn&rsquo;t silently blown up?",
            "<p><strong>1. Importance Sampling Intuition:</strong> Suppose collapse happens 1 in 1,000 times under the true distribution <i>p</i>. Crude Monte Carlo with 400 draws sees 0 collapses and guesses &ldquo;risk = 0&rdquo;! Instead, we sample from a shifted proposal <i>q</i> that puts 40% of draws near collapse, then multiply every draw by the <strong>likelihood ratio (importance weight)</strong> <i>w<sub>i</sub></i> = <i>p</i>(&omega;<sub><i>i</i></sub>) / <i>q</i>(&omega;<sub><i>i</i></sub>) so the weighted average stays <strong>100% unbiased</strong>: &Eopf;<sub><i>q</i></sub>[<i>w</i> &middot; <i>h</i>] = &int; (<i>p</i>/<i>q</i>) <i>h</i> <i>q</i> = &Eopf;<sub><i>p</i></sub>[<i>h</i>]. For shifted Gaussians, <i>p</i>/<i>q</i> = exp(&minus;&delta;<sup>&top;</sup>(<i>u</i> &minus; &delta;/2)) is the <strong>Girsanov ratio</strong> (Gate G08 checks its first 3 moments equal 1, 0, 1).</p>"
            "<p><strong>2. Defensive Mixture &amp; Cornuet DM-AMIS:</strong> Mixing &varepsilon;<sub>def</sub> = 14% of the true prior <i>p</i> back into <i>q</i> guarantees <i>w<sub>i</sub></i> &le; 1/&varepsilon;<sub>def</sub> (weights can NEVER explode to infinity!). Across <i>T</i> adaptive batches, <strong>Cornuet DM-AMIS</strong> divides <i>p</i>(&omega;<sub><i>i</i></sub>) by the pooled mixture (1/<i>T</i>)&Sigma;<sub><i>t</i></sub> <i>q<sub>t</sub></i>(&omega;<sub><i>i</i></sub>) (Eq. 20), bounding every weight analytically by <i>W</i><sub>max</sub> = 331.7.</p>"
            "<p><strong>3. Effective Sample Size (ESS) &amp; PSIS k&#x0302;<sub>ZS</sub>:</strong> <code>ESS = (sum w_i)^2 / sum(w_i^2)</code> tells you how many &ldquo;equivalent unweighted draws&rdquo; you really have. <strong>PSIS</strong> (Pareto-Smoothed Importance Sampling, Vehtari et al.) fits a <strong>Generalized Pareto Distribution (GPD)</strong> to the top 20% largest weights to estimate the tail-heaviness shape parameter <strong><i>k&#x0302;</i></strong> using the <strong>Zhang &amp; Stephens (2009)</strong> empirical-Bayes estimator (see Drawing 0B-d): <i>k&#x0302;</i> &lt; 0 means bounded weights; <i>k&#x0302;</i> &lt; 0.5 means finite variance (Central Limit Theorem works!); <i>k&#x0302;</i> &ge; 0.7 means a few giant weights hijacked the estimate.</p>",
            "<p><strong>ESS collapse example:</strong> Take <i>N</i> = 100 samples where 1 draw has weight <i>w</i><sub>1</sub> = 99 and 99 draws have weight <i>w</i> = 0.01: <code>sum w = 100</code>, <code>sum w^2 &approx; 9801</code> &rArr; <strong>ESS = 10,000 / 9,801 = 1.02</strong>! (99 draws were wasted!)</p>"
            f"<p><strong>EQ-JEPA Cornuet DM-AMIS measured:</strong> max <i>w<sub>i</sub></i> / <i>w&#x0304;</i> = <strong>{l4['max_w_over_mean']:.2f} &le; {l4['analytic_w_max']:.1f}</strong>, Zhang&ndash;Stephens <strong><i>k&#x0302;</i><sub>ZS</sub> = {l4['mean_k_hat_zs']:.2f} &lt; 0.5</strong>, achieving <strong>{l4['vrf_vs_mc']:.2f}&times; Variance Reduction Factor (VRF)</strong> over Crude MC!</p>",
            "<strong>G11&prime; PASS</strong> requires ALL THREE: <code>k_hat_ZS &lt; 0.5</code>, <code>max(w)/mean(w) &le; W_max</code> (implementation certificate!), and <code>ESS/N &ge; 1/W_max</code>. Notice we use PSIS strictly as a <em>diagnostic</em> (never mutating raw weights) to preserve exact unbiasedness I4.",
        ),
        _test_card(
            "Test 9",
            "VaR vs. CVaR, Joint Elicitability (Fissler&ndash;Ziegel), MFIS Filtration Unbiasedness &amp; Bootstrap",
            "Invariant I3, Gate G22 (L4)",
            "Why score (VaR, CVaR) jointly with Fissler&ndash;Ziegel, why does deterministic fallback bias CVaR by &minus;14.5%, and why must bootstrap re-estimate VaR?",
            "<ul>"
            "<li><strong>VaR<sub>0.99</sub> vs. CVaR<sub>0.99</sub> (Drawing 0B-c):</strong> VaR<sub>0.99</sub> is simply the 99th percentile cutoff&mdash;it tells you nothing about whether the worst 1% is 10% damage or total collapse (100% loss)! <strong>CVaR<sub>0.99</sub></strong> (Expected Shortfall) is the <em>average loss inside that worst 1% tail</em>. Rockafellar&ndash;Uryasev (Eq. 17) writes it cleanly as an expectation of tail excess (<i>Y</i> &minus; <i>v</i>)<sup>+</sup>.</li>"
            "<li><strong>Strict Proper Score &amp; Elicitability (Fissler&ndash;Ziegel):</strong> A scoring rule is <em>strictly consistent</em> if the only way to minimize your expected penalty is to report the exact truth (just like squared error elicits the mean, and pinball loss elicits a quantile). Gneiting (2011) proved no single score can elicit CVaR <em>alone</em>&mdash;you can cheat! Fissler &amp; Ziegel (2016) proved you <em>can</em> score the pair (VaR, CVaR) jointly using <i>S</i><sub>FZ</sub>(<i>v</i>, <i>c</i>; <i>y</i>) (Eq. 17 &amp; Figure 3c).</li>"
            "<li><strong>MFIS Control Variate &amp; Filtration &mathfrak;F (Gate G22):</strong> To save FEM calls without biasing CVaR, we run fast SeisGNO on all <i>N</i> draws and run expensive FEM on a random subset &xi;<sub><i>i</i></sub> &sim; Bern(<i>p<sub>i</sub></i>), forming <code>g_LF + (xi_i / p_i) * (g_HF - g_LF)</code>. As long as <i>p<sub>i</sub></i> &gt; 0 is fixed <em>before</em> flipping coin &xi;<sub><i>i</i></sub> (&ldquo;&mathfrak;F-measurable&rdquo;), E[&xi;<sub><i>i</i></sub>/<i>p<sub>i</sub></i>] = <i>p<sub>i</sub></i>/<i>p<sub>i</sub></i> = 1 cancels the surrogate completely! Dropping randomization when &eta; &le; &eta;* (deterministic fallback only) leaves every unqueried SeisGNO error permanently baked into CVaR.</li>"
            "<li><strong>Bootstrap Confidence Intervals (A25):</strong> To compute a 95% CI around CVaR, we resample weights 200 times (Bayesian/Poisson bootstrap) and <em>re-estimate the quantile v&#x0302;<sub>b</sub> inside every replicate</em>&mdash;freezing v&#x0302; would artificially shrink error bars!</li>"
            "</ul>",
            f"<p><strong>VaR vs. CVaR on Ridgecrest:</strong> 99th percentile <strong>VaR<sub>0.99</sub> = {l4['var_ref']:.3f}</strong> (looks mild: 9.2% loss!), yet because rare collapses sit at 1.0, the worst-1% average is <strong>CVaR<sub>0.99</sub> = {l4['cvar_ref']:.3f}</strong> (58.1% loss &mdash; 6.3&times; larger!).</p>"
            f"<p><strong>Gate G22 (200 replications, true CVaR<sub>0.95</sub> = {g22['cvar_true']:.3f}):</strong></p>"
            "<ul>"
            f"<li>Deterministic fallback only: mean = {g22['det_fallback_mean']:.3f} &rArr; <strong>{g22['det_fallback_rel_bias_pct']:+.2f}% bias (FAIL!)</strong>.</li>"
            f"<li>SeisGNO Tier-A (<i>p</i>=1) + Tier-B (&pi;<sub><i>i</i></sub>&gt;0): mean = {g22['tier_ab_mean']:.3f} &rArr; <strong>{g22['tier_ab_rel_bias_pct']:+.2f}% bias (PASS!)</strong> with lowest RMSE ({g22['tier_ab_rmse']:.4f}).</li>"
            "</ul>",
            "Lower Fissler&ndash;Ziegel <i>S</i><sub>FZ</sub> = better joint (VaR, CVaR) forecast; Gate G22 PASS requires |bias| &lt; 2% on Tier-A+B AND confirms deterministic-only fails.",
        ),
        _test_card(
            "Test 10",
            "Compound Window-Max Risk, Bayesian Particle Filtering, CRN &amp; Preposterior Signed VoI",
            "Gates G12, G23 (L5)",
            "How do we turn single-earthquake loss into 7-day survival risk, update beliefs about hidden building damage from noisy sensors, and test whether an inspection is worth paying for?",
            "<ul>"
            "<li><strong>Compound Window Max <i>W</i> = max(<i>Y</i><sub>1</sub>, &hellip;, <i>Y<sub>N</sub></i>):</strong> Over a 7-day aftershock window, a random number <i>N</i> of earthquakes occur. The worst loss stays below <i>y</i> iff ALL <i>N</i> events stay below <i>y</i>: <i>P</i>(<i>W</i> &le; <i>y</i>) = E[<i>F<sub>Y</sub></i>(<i>y</i>)<sup><i>N</i></sup>], which evaluates in closed form via the Poisson/NegBin generating function (Eq. 22). Because real aftershocks hit the <em>same</em> weakening building (correlated marks), A30 brackets true CVaR between the <strong>comonotone</strong> lower bound (all events share worst damage) and the <strong>i.i.d.</strong> upper bound.</li>"
            "<li><strong>Bayesian Particle Filter &amp; Common Random Numbers (CRN, A31):</strong> We represent uncertainty about hidden damage <i>D</i> using <i>K</i> weighted hypotheses (&ldquo;particles&rdquo;). When an SHM sensor reads <i>o</i>, each particle&rsquo;s weight updates by Bayes&rsquo; rule: <i>w<sub>k</sub></i>&prime; &prop; <i>w<sub>k</sub></i> &middot; <i>p</i>(<i>o</i> | <i>D<sub>k</sub></i>). <strong>CRN</strong> means evaluating Policy A vs. Policy B on the <em>exact same random earthquakes &amp; sensor noises</em> so differences are real policy improvements, not lucky coin flips!</li>"
            "<li><strong>Preposterior Value of Information (VoI, A33&ndash;A34):</strong> Before paying for an inspection, we compute our best action cost <em>today</em> minus the expected best action cost <em>averaged over all 17 possible sensor readings o<sub>m</sub></em> we might see tomorrow. If the sensor can flip our decision (e.g., avoid an unnecessary bridge closure when damage is actually mild), VoI is positive; if the sensor cannot change our mind, a convex CVaR penalty can make gross VoI slightly negative via Jensen&rsquo;s inequality!</li>"
            "</ul>",
            f"<p><strong>Ridgecrest 7-day Window Diagnostics (A29&ndash;A30):</strong> &Lambda; &middot; <i>P</i>(<i>Y</i>&gt;0) = <code>{wdiag['lam_p_pos']:.4f} &gt; 0.01005</code> (non-degenerate!), <i>P</i>(<i>W</i>=0) = <code>{wdiag['p_zero']:.3f}</code>, and comonotone bracket <strong>[{wdiag['cvar_comonotone']:.3f}, {wdiag['cvar_alpha']:.3f}]</strong>.</p>"
            f"<p><strong>Signed VoI live proof (Figure 4b):</strong> At mild uncertain damage (&mu;<sub><i>D</i></sub> = 0.05, switch prob. = 64%), gross VoI = <strong>+{l5['max_gross_voi']:.4f}</strong>; at severe damage (&mu;<sub><i>D</i></sub> = 0.65, already forced to close), gross VoI = <strong>{l5['min_gross_voi']:.4f}</strong> (negative Jensen effect!).</p>",
            "<strong>PASS (G12 &amp; G23)</strong>: comonotone &le; i.i.d. bracket holds, zero RNG bleed across policy copies (CRN exact), Exact MCKP DP spends within budget with zero duality gap, and signed VoI is reported honestly without clamping.",
        ),
    ]

    cheat_rows = [
        ("Fano Dispersion", "L0", "Var(N) / Mean(N)", "Are quakes independent (1.0) or clustered (&gg;1)?", f"Raw: {l02['weekly_dispersion_raw']:.1f} | Declust.: {l02['weekly_dispersion_declustered']:.2f}"),
        ("Randomized PIT + KS", "L0 (G01)", "max |F̂_PIT(u) &minus; u| &rarr; p-val", "Are discrete count error bars calibrated?", "KS p = 0.309 (&ge; 0.05 PASS)"),
        ("Log-Likelihood Skill", "L0 (G02)", "&Delta;log L / N (nats/ev)", "Higher probability on unseen future quakes?", "+2.99 nats/ev (&gt; 0 PASS*)"),
        ("SIGReg + Part. Ratio", "L0 (G03)", "Epps&ndash;Pulley CF; (&Sigma;&lambda;)&sup2;/&Sigma;&lambda;&sup2;", "Did JEPA latent space avoid collapse?", "PR = 17.32 (&ge; 8.0 PASS)"),
        ("Kostrov Moment Ratio", "L0 (G04)", "M&#x0307;_bg / M&#x0307;_tectonic", "Does background seismicity match plate motion?", "0.630 (&isin; [0.4, 2.0] PASS*)"),
        ("CSEP Spatial S-Test", "L1 (G05)", "&zeta; = P(S_sim &le; S_obs | N)", "Did quakes land in high-prob fault zones?", "91.6% pass (&ge; 80% PASS)"),
        ("Baker&ndash;Jayaram RMSE", "L2 (G06/07)", "|sd&minus;1|; 40&times;40 corr RMSE", "Realistic spectral variance &amp; cross-period corr?", f"{l02['g06_max_sd_err']:.4f}; {l02['g07_bj_corr_rmse']:.4f} (PASS)"),
        ("Girsanov 3-Moment", "L2 (G08)", "E[w]=1, E[wu]=0, E[wu&sup2;]=1", "Is IS tilt mathematically unbiased?", "err = 0.029 (&lt; 0.05 PASS)"),
        ("Pinball + Conformal", "L3 (G20)", "P(err &le; c_conf &middot; q&#x0302;(&eta;))", "Distribution-free &ge;90% error bound online?", f"r = {sg['cal_stats']['pearson_r_cal']:.3f}, Cov = {100*sg['overall_conformal_coverage']:.0f}%"),
        ("Fissler&ndash;Ziegel Score", "L4 (I3)", "S_FZ(v, c; y) (joint)", "Strictly proper joint (VaR, CVaR) ranking", "Unique min at (v*, c*)"),
        ("MFIS G22 Unbiased", "L4 (G22)", "200-rep mean vs analytic", "Zero bias from SeisGNO surrogate in CVaR?", f"Tier A+B: {g22['tier_ab_rel_bias_pct']:+.2f}% (Det: {g22['det_fallback_rel_bias_pct']:+.2f}%)"),
        ("PSIS k&#x0302;_ZS &amp; W_max", "L4 (G11')", "GPD tail shape; max w/w&#x0304;", "Finite IS weight variance &amp; valid CLT CIs?", f"k̂_ZS = {l4['mean_k_hat_zs']:.2f} &lt; 0.5, w &le; {l4['analytic_w_max']:.0f}"),
        ("Window A29 / A30", "L5 (G23)", "&Lambda;P(Y&gt;0)&gt;0.01; como &le; iid", "Non-degenerate window VaR &amp; mark bracket?", f"{wdiag['lam_p_pos']:.3f}; [{wdiag['cvar_comonotone']:.3f}, {wdiag['cvar_alpha']:.3f}]"),
        ("Preposterior VoI", "L5 (G12)", "min J(b) &minus; E_o[min J(b_o)]", "Does an SHM inspection pay for itself?", f"Signed [{l5['min_gross_voi']:+.3f}, {l5['max_gross_voi']:+.3f}]"),
    ]
    cheat_html = "\n".join(
        f"<tr><td><strong>{name}</strong></td><td><code>{lyr}</code></td><td><code>{stat}</code></td>"
        f"<td style=\"white-space:normal;\">{q}</td><td class=\"num\">{res}</td></tr>"
        for name, lyr, stat, q, res in cheat_rows
    )

    return f"""
    <!-- =================================================================== -->
    <!-- SECTION 0: DETAILED PRIMER ON POINT PROCESSES & STATISTICAL TESTS   -->
    <!-- =================================================================== -->
    <h2 id="sec-primer">0. Detailed Primer: Point Processes &amp; Every Statistical Test Explained From Scratch</h2>
    <p>
      If you are coming to EQ-JEPA from structural mechanics, CFD, or deep learning rather than statistical seismology or rare-event Monte Carlo, terms like <em>Janossy density</em>, <em>Hawkes self-excitation</em>, <em>randomized discrete PIT</em>, <em>CSEP S-test</em>, <em>PSIS k&#x0302;<sub>ZS</sub></em>, and <em>Fissler&ndash;Ziegel elicitability</em> can feel like a foreign language. This self-contained guide builds every single concept and statistical test from first principles&mdash;with visual drawings, plain-English intuition, worked numerical examples, and an interactive lab&mdash;so you can read Sections 1&ndash;8 with 100% clarity.
    </p>

    <h3 id="sec-pp-basics">0.1 What Is a Point Process? (And Why Earthquakes Break Standard Time-Series Models)</h3>
    <p>
      In CFD or structural dynamics, data live on a <strong>regular fixed grid</strong>: you measure velocity or roof displacement at every tick <i>t</i> = 0.00, 0.02, 0.04, &hellip; seconds. Earthquakes are fundamentally different: you do <em>not</em> know in advance <em>when</em> the next earthquake will happen, <em>where</em> it will strike, or <em>how big</em> it will be. A random set of event times and properties <code>{{(t_1, x_1, M_1), (t_2, x_2, M_2), ..., (t_N, x_N, M_N)}}</code>&mdash;where even the total number of events <i>N</i> is random&mdash;is called a <strong>Marked Spatio-Temporal Point Process</strong> (the location and magnitude <code>x_i = (lon, lat, depth, M)</code> attached to each timestamp are its &ldquo;marks&rdquo;).
    </p>
    <p>
      The central mathematical object of any point process is its <strong>conditional intensity function</strong> &lambda;(<i>t</i>, <b>x</b>, <i>M</i> | &mathcal;H<sub><i>t</i></sub>): think of it as the <em>instantaneous earthquake hazard rate</em> right now, given everything in the historical catalog &mathcal;H<sub><i>t</i></sub> up to time <i>t</i>. Integrating &lambda; over a future 7-day forecast window [<i>t</i>, <i>t</i> + &Delta;] gives the expected number of earthquakes &Lambda;(<i>t</i>, &Delta;) = &int;<sub><i>t</i></sub><sup><i>t</i>+&Delta;</sup> &lambda;(<i>s</i> | &mathcal;H<sub><i>t</i></sub>) d<i>s</i>:
    </p>
    {eq_block_fn(eqs, "eqP1", highlight=True)}
    {svg_card_fn(svgs, "pp_primer", "0A", "Visual introduction to point processes: (a) a memoryless Homogeneous Poisson process has flat intensity &lambda;(t) = &mu;_bg and count variance equal to mean (Fano = 1); (b) a real Self-Exciting Hawkes / ETAS process jumps after every quake via Utsu productivity and decays by Omori&ndash;Utsu power law, driving California&rsquo;s raw weekly Fano dispersion to 146.7; (c) Janossy factorization splits event count from spatial-magnitude marks, while exact thinning isolates engineering-relevant quakes (M &ge; 4.5, R &le; 120 km); (d) Negative Binomial mixes Poisson over a Gamma rate multiplier to capture heavy aftershock count tails.")}

    <div class="callout info">
      <strong>Five Point-Process Building Blocks You Will See Throughout This Monograph:</strong>
      <ol>
        <li><strong>Poisson vs. Self-Exciting Hawkes / ETAS:</strong> In a <em>Homogeneous Poisson process</em> (Drawing 0A-a), earthquakes have zero memory&mdash;a magnitude-7 mainshock does not raise the chance of an earthquake one minute later. In real crust, stress transfer means every earthquake temporarily raises the intensity by an <em>Utsu productivity jump</em> 10<sup>&alpha;(<i>M<sub>i</sub></i>&minus;<i>M<sub>c</sub></i>)</sup> that fades away slowly as 1/(<i>t</i> &minus; <i>t<sub>i</sub></i> + &tau;<sub>0</sub>)<sup><i>p</i></sup> (the <em>Omori&ndash;Utsu law</em>, Drawing 0A-b). Because aftershocks trigger their own sub-aftershocks (&ldquo;Epidemic-Type Aftershock Sequence&rdquo; = <strong>ETAS</strong>), activity arrives in giant cascades!</li>
        <li><strong>Declustering (and why EQ-JEPA refuses to do it):</strong> Traditional seismic hazard maps run an algorithm (e.g., <em>Gardner&ndash;Knopoff</em>) to delete aftershocks until the remaining catalog looks memoryless (California dispersion drops from <code>146.7 &rarr; 1.02</code>). That works for 50-year building codes, but during an active sequence like Ridgecrest (July 2019), aftershocks boost 7-day catastrophic risk by <strong>+1309%</strong> (Table 1). EQ-JEPA therefore learns directly on the <em>raw undeclustered</em> catalog!</li>
        <li><strong>Negative Binomial (Gamma&ndash;Poisson Mixture, Eq. P2):</strong> Even after conditioning on past history &mathcal;H<sub><i>t</i></sub>, we don&rsquo;t know hidden fault friction or unobserved small foreshocks, so next week&rsquo;s true effective rate &Lambda;&#x0303; is itself uncertain. Putting a Gamma distribution over the Poisson rate yields a <strong>Negative Binomial</strong> count distribution with the <em>same</em> mean &Lambda; but extra variance &Lambda;<sup>2</sup>/<i>r</i> (Drawing 0A-d). Smaller <i>r</i> = burstier tails; as <i>r</i> &rarr; &infin;, it smoothly becomes exact Poisson!</li>
        <li><strong>Janossy Density (Why <i>N</i>! appears in Eq. 3):</strong> How do you write the probability density of observing an <em>unordered set</em> of <i>N</i> earthquakes {{<i>x</i><sub>1</sub>, &hellip;, <i>x<sub>N</sub></i>}}? First pay the probability <i>P</i>(<i>N</i>) of getting count <i>N</i>; then pay &prod;<sub><i>i</i>=1</sub><sup><i>N</i></sup> <i>f<sub>t</sub></i>(<i>x<sub>i</sub></i>) for their locations and magnitudes; finally multiply by <i>N</i>! because any of the <i>N</i>! labelings of those <i>N</i> events produces the exact same physical set! That product <code>j_N = N! * P(N) * prod f_t(x_i)</code> is the <strong>Janossy density</strong>.</li>
        <li><strong>Exact Thinning (&Lambda;<sub>eng</sub>):</strong> A magnitude-2.5 quake 300 km away cannot damage a building. A fundamental theorem of point processes says: if you independently keep each event with probability <i>p</i><sub>keep</sub> = <i>p</i><sub>mag</sub>(<i>M</i> &ge; 4.5) &middot; <i>p</i><sub>spatial</sub>(<i>R</i> &le; 120 km), the surviving &ldquo;engineering earthquakes&rdquo; form an exact point process with thinned rate <strong>&Lambda;<sub>eng</sub> = &Lambda;<sub>total</sub> &middot; <i>p</i><sub>keep</sub></strong> (Drawing 0A-c).</li>
      </ol>
    </div>
    {eq_block_fn(eqs, "eqP2")}

    <!-- INTERACTIVE LAB 0: POISSON vs NEGBIN & RANDOMIZED DISCRETE PIT -->
    <div class="calc-card" style="border-top-color: var(--accent);">
      <h4 style="color: var(--accent);">Interactive Lab 0 &mdash; Point-Process Overdispersion (Poisson vs. NegBin) &amp; Randomized Discrete PIT Explorer</h4>
      <div class="calc-grid">
        <div class="calc-controls">
          <div class="calc-row"><label for="c0-lam">Expected 7-Day Count &Lambda;</label><input id="c0-lam" type="range" min="0.5" max="20.0" step="0.5" value="5.0" oninput="updCalc0()"><output id="c0-lam-o">5.0</output></div>
          <div class="calc-row"><label for="c0-r">NegBin Dispersion <i>r</i>(<i>z<sub>t</sub></i>)</label><input id="c0-r" type="range" min="0.5" max="50.0" step="0.5" value="2.0" oninput="updCalc0()"><output id="c0-r-o">2.0</output></div>
          <div class="calc-row"><label for="c0-nobs">Observed Integer Count <i>N</i><sub>obs</sub></label><input id="c0-nobs" type="range" min="0" max="30" step="1" value="8" oninput="updCalc0()"><output id="c0-nobs-o">8</output></div>
          <div class="calc-row"><label for="c0-u">Randomizer Draw <i>U</i> &sim; Uniform(0,1)</label><input id="c0-u" type="range" min="0.00" max="1.00" step="0.05" value="0.50" oninput="updCalc0()"><output id="c0-u-o">0.50</output></div>
        </div>
        <div class="calc-out" id="calc0-out"></div>
      </div>
    </div>

    <h3 id="sec-stats-guide">0.2 Every Statistical Test &amp; Estimator in EQ-JEPA Explained in Detail</h3>
    <p>
      Below is Drawing 0B visualizing the four flagship statistical diagnostics, followed by a complete, step-by-step detailed guide to all <strong>10 statistical tests and estimators</strong> used across Layers L0&ndash;L5 (every card can be collapsed/expanded, and includes a concrete worked numerical example).
    </p>
    {svg_card_fn(svgs, "stats_primer", "0B", "Visual field guide to the four flagship statistical diagnostics: (a) why discrete integer counts create staircase CDFs requiring Randomized PIT inside the jump before running the Kolmogorov&ndash;Smirnov (KS) gap test (Gate G01); (b) how the CSEP one-sided spatial S-test checks whether observed locations surprise the model&rsquo;s simulated null distribution (Gate G05); (c) why VaR_0.99 misses the collapse spike at loss = 1.0 whereas CVaR_0.99 captures the worst-1% center of mass (Invariant I3); (d) how PSIS Generalized Pareto tail shape k&#x0302;_ZS certifies finite variance (k&#x0302; &lt; 0.5) vs. broken importance weights (k&#x0302; &ge; 0.7, Gate G11&prime;).")}
    {eq_block_fn(eqs, "eqP3")}
    {eq_block_fn(eqs, "eqP4")}

    <div class="explain-stack">
      {"".join(cards)}
    </div>

    <h3 id="sec-cheat-sheet">0.3 Quick-Reference Statistical Test Cheat Sheet</h3>
    <div class="table-wrap">
      <div class="table-cap"><strong>Table 0.</strong> One-glance dictionary of every statistical test &amp; diagnostic referenced in Sections 1&ndash;8.</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Test / Estimator</th><th>Layer (Gate)</th><th>Core Statistic</th><th>Plain-English Purpose</th><th class="num">EQ-JEPA Result</th></tr></thead>
          <tbody>{cheat_html}</tbody>
        </table>
      </div>
    </div>
"""


def build_inline_explainers(verif: dict) -> dict[str, str]:
    """Return short, context-pinned Plain-English callout boxes inserted right inside Sections 2-6."""
    l4 = verif["l4_mfis"]
    g22 = verif["g22_unbiasedness"]
    return {
        "l0_janossy": (
            '<div class="callout ok">'
            '<strong>Plain-English Reading Aid (Janossy &amp; PIT):</strong> Think of Eq. (3) as scoring two questions at once: '
            '<em>&ldquo;Did we predict the right number of earthquakes?&rdquo;</em> (the NegBin count term) + '
            '<em>&ldquo;Did they hit the right faults and magnitudes?&rdquo;</em> (the sum of log <i>f<sub>t</sub></i>(<i>x<sub>i</sub></i>)). '
            'And in Eq. (4), Randomized PIT simply checks whether our predicted count percentiles match reality uniformly&mdash;see <a href="#sec-stats-guide">Section 0.2 (Tests 2&ndash;4)</a> for worked numbers!'
            '</div>'
        ),
        "l2_girsanov": (
            '<div class="callout ok">'
            '<strong>Plain-English Reading Aid (Girsanov Tilt &amp; Defensive Mixture):</strong> Shifting a standard bell curve &mathcal;N(0, 1) to the right by &delta; = +1.5 lets us generate lots of strong ground motions without wasting 99% of runs on tiny tremors. Eq. (8) gives the exact correction factor <i>w</i> = <i>p</i>/<i>q</i> so every re-weighted expectation stays 100% faithful to reality, and mixing &varepsilon;<sub>def</sub> = 14% of the unshifted bell curve guarantees no single draw can ever get a weight larger than 1/0.14 = 7.14&times;.'
            '</div>'
        ),
        "l3_conformal": (
            '<div class="callout ok">'
            '<strong>Plain-English Reading Aid (Why Conformal Prediction Needs Zero Gaussian Assumptions):</strong> Unlike classical &plusmn;2&sigma; error bars (which fail badly on skewed nonlinear structural errors), Split-Conformal Prediction (Eq. 15 &amp; Eq. P4) simply ranks how much true FEM errors exceeded our initial quantile curve on a held-out calibration set and scales the curve up to the 90th-percentile rank&mdash;guaranteeing &ge;90% coverage by pure symmetry (<a href="#sec-stats-guide">Section 0.2, Test 7</a>).'
            '</div>'
        ),
        "l4_fz_mfis": (
            '<div class="callout ok">'
            f'<strong>Plain-English Reading Aid (Fissler&ndash;Ziegel &amp; Gate G22):</strong> CVaR<sub>0.99</sub> ({l4["cvar_ref"]:.3f}) is the average loss inside the worst 1% of earthquakes, while VaR<sub>0.99</sub> ({l4["var_ref"]:.3f}) is just the 99th-percentile threshold. Eq. (17) scores both jointly so no model can game CVaR. In Eq. (18), running expensive FEM whenever SeisGNO flags high error (Tier A) is safe <em>only</em> if we also spot-check SeisGNO randomly in its &ldquo;trusted&rdquo; zone (Tier B)&mdash;without those random spot-checks, hidden surrogate optimism biases CVaR by <strong>{g22["det_fallback_rel_bias_pct"]:+.2f}%</strong> (<a href="#sec-stats-guide">Test 9</a>)!'
            '</div>'
        ),
        "l5_window_voi": (
            '<div class="callout ok">'
            '<strong>Plain-English Reading Aid (Compound Window &amp; Preposterior VoI):</strong> Eq. (22) turns a single-earthquake loss distribution into &ldquo;what is the <em>worst</em> damage my bridge suffers over an entire 7-day aftershock week?&rdquo; Eq. (23) computes <strong>Value of Information (VoI)</strong>: imagine paying $10k for an SHM sensor before deciding whether to close a bridge. VoI simulates all 17 plausible sensor readings, checks whether each reading would actually change your decision, and averages the expected savings&mdash;if you would close the bridge no matter what the sensor says, information has zero (or slightly negative, under nonlinear risk penalties) value (<a href="#sec-stats-guide">Test 10</a>)!'
            '</div>'
        ),
    }
