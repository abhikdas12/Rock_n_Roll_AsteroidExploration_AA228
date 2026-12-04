"""
belief.py: the agent's belief about the asteroid surface.

One latent value per site, f_i, with q_i = 100 * Phi(f_i) (asteroid.py). The
belief is a single Gaussian over the whole map,

    b(f) = N(f | mu, Sigma)          mu: (n,), Sigma: (n, n)

starting at the prior N(0, K) that generated the asteroid (textbook 19.1).

Updates
    Orbit readings (asteroid.Observation, latent space): exact Kalman update,
        textbook eqs. 19.14-19.16 with O_s selecting the sites in view and
        Sigma_o = diag(sigma_j^2). The predict step is the identity (the surface
        doesn't change), so only the update runs. Equivalent to Gaussian
        conditioning, eqs. 3.25-3.26.
    Landing outcomes (asteroid.LandingResult): good / mid / bad has a non-Gaussian
        likelihood, P(outcome | f_i) = outcome_probs(100 * Phi(f_i)). The touchdown
        site's marginal is updated numerically (Gauss-Hermite quadrature), refit as
        a Gaussian, and the change is passed to every other site through Sigma
        (assumed-density filtering). Exact for the rest of the map given f_i.

Correlated vs independent
    CorrelatedBelief keeps the full prior covariance K, so one reading moves every
    site correlated with it. IndependentBelief starts from diag(K) and runs the
    same equations; with a diagonal Sigma only the observed sites ever change.
    The two differ in nothing else, for a clean comparison.

Readouts for the agent (encode_state / features, ETC, POMCP later)
    mean(), var(), std()          latent marginals
    quality_mean()                E[q] per site, in closed form
    outcome_probs()               expected P(good), P(mid), P(bad) per site
    sample_latent(), sample_quality()   whole-map samples from the belief
    copy()                        independent copy (for planning / rollouts)

Agent wiring:
    SarsaAgent(belief_init=lambda: CorrelatedBelief(grid), belief_update=update_belief)
"""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

import config
from asteroid import LandingResult, Observation, correlation_matrix, outcome_probs


def _quadrature(n_points=None):
    '''Gauss-Hermite nodes and weights for E[g(x)], x ~ N(0, 1): sum_k w_k g(x_k).'''
    x, w = hermgauss(config.BELIEF_QUAD_POINTS if n_points is None else n_points)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


class GaussianBelief:
    '''N(mu, Sigma) over the latent field. Use CorrelatedBelief / IndependentBelief.'''

    def __init__(self, prior_cov, prior_mean=None):
        prior_cov = np.asarray(prior_cov, dtype=float)
        n = prior_cov.shape[0]
        self.mu = np.zeros(n) if prior_mean is None else np.asarray(prior_mean, dtype=float).copy()
        self.Sigma = prior_cov.copy()
        self.n_readings = 0                     # orbit readings folded in
        self.n_landings = 0                     # landing outcomes folded in
        self._x, self._w = _quadrature()

    @property
    def n_sites(self):
        return len(self.mu)

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------
    def update(self, obs):
        '''Fold in an asteroid.Observation or asteroid.LandingResult (None is ignored).
        Returns self, so it can be used as belief_update(belief, obs).'''
        if obs is None:
            return self
        if isinstance(obs, Observation):
            if obs.space != "latent":
                raise ValueError("the Gaussian belief needs latent-space readings "
                                 "(config.OBS_SPACE = 'latent')")
            self._update_readings(obs.sites, obs.values, obs.sigmas)
        elif isinstance(obs, LandingResult):
            self._update_landing(obs.site, obs.outcome)
        else:
            raise TypeError(f"unknown observation type {type(obs).__name__}")
        return self

    def _update_readings(self, sites, values, sigmas):
        '''Kalman update for m readings at sites v (eqs. 19.14-19.16 with O_s selecting v):
            S   = Sigma_vv + diag(sigma^2)              innovation covariance (m, m)
            mu  = mu + Sigma_:v S^-1 (z - mu_v)
            Sigma = Sigma - Sigma_:v S^-1 Sigma_v:'''
        v = np.asarray(sites, dtype=int)
        z = np.asarray(values, dtype=float)
        r = np.asarray(sigmas, dtype=float) ** 2
        C = self.Sigma[:, v]                                    # (n, m): columns for the sites in view
        S = C[v, :] + np.diag(r)                                # (m, m)
        cf = cho_factor(S)
        self.mu += C @ cho_solve(cf, z - self.mu[v])
        self.Sigma -= C @ cho_solve(cf, C.T)
        self._tidy()
        self.n_readings += len(v)

    def _update_landing(self, site, outcome):
        '''Assumed-density update for a landing outcome at `site`:
        1. exact posterior of f_i on quadrature nodes: prior N(mu_i, v_i) x P(outcome | f_i)
        2. refit as N(m, v') by matching mean and variance
        3. pass the change to the other sites through their covariance with site i
           (p(f_others | f_i) is unchanged, so this is exact given the refit marginal):
               mu    += Sigma_:i / v_i * (m - mu_i)
               Sigma += Sigma_:i Sigma_i: * (v' - v_i) / v_i^2'''
        i = int(site)
        j = config.OUTCOMES.index(outcome)
        mu_i, v_i = self.mu[i], self.Sigma[i, i]
        f = mu_i + np.sqrt(v_i) * self._x                       # quadrature nodes for f_i
        lik = outcome_probs(100 * norm.cdf(f))[:, j]            # P(outcome | f_i) at each node
        w = self._w * lik
        if w.sum() <= 0:
            return                                              # outcome impossible under the belief; skip
        w /= w.sum()
        m = w @ f
        v_new = max(w @ (f - m) ** 2, 1e-12)

        c = self.Sigma[:, i].copy()
        self.mu += c / v_i * (m - mu_i)
        self.Sigma += np.outer(c, c) * (v_new - v_i) / v_i ** 2
        self._tidy()
        self.n_landings += 1

    def _tidy(self):
        '''Keep Sigma symmetric with a positive diagonal against round-off.'''
        self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)
        d = np.diag_indices_from(self.Sigma)
        self.Sigma[d] = np.maximum(self.Sigma[d], 1e-12)

    # ------------------------------------------------------------------
    # Readouts
    # ------------------------------------------------------------------
    def mean(self):
        '''latent posterior mean per site, (n,)'''
        return self.mu.copy()

    def var(self):
        '''latent posterior variance per site, (n,)'''
        return np.diag(self.Sigma).copy()

    def std(self):
        return np.sqrt(self.var())

    def quality_mean(self):
        '''E[q_i] = E[100 Phi(f_i)] = 100 Phi(mu_i / sqrt(1 + var_i)), exact for a Gaussian marginal'''
        return 100 * norm.cdf(self.mu / np.sqrt(1 + self.var()))

    def outcome_probs(self, sites=None):
        '''expected landing-outcome probabilities, averaged over each site's marginal:
        E[outcome_probs(100 Phi(f_i))], columns in config.OUTCOMES order. (n, 3) or (len(sites), 3)'''
        idx = np.arange(self.n_sites) if sites is None else np.atleast_1d(np.asarray(sites, dtype=int))
        f = self.mu[idx, None] + np.sqrt(self.Sigma[idx, idx])[:, None] * self._x[None, :]   # (k, Q)
        P = outcome_probs(100 * norm.cdf(f))                    # (k, Q, 3)
        return np.einsum("q,kqj->kj", self._w, P)

    def sample_latent(self, n_samples=1, rng=None):
        '''whole-map samples f ~ N(mu, Sigma), (n_samples, n_sites)'''
        rng = np.random.default_rng() if rng is None else rng
        L = np.linalg.cholesky(self.Sigma + config.CHOLESKY_NONZERO * np.eye(self.n_sites))
        return self.mu + rng.standard_normal((n_samples, self.n_sites)) @ L.T

    def sample_quality(self, n_samples=1, rng=None):
        '''whole-map samples of q = 100 Phi(f), (n_samples, n_sites)'''
        return 100 * norm.cdf(self.sample_latent(n_samples, rng))

    def mean_std(self):
        '''one-number summary of how much of the map is still unknown'''
        return float(np.mean(self.std()))

    def copy(self):
        b = object.__new__(type(self))
        b.__dict__.update(self.__dict__)
        b.mu, b.Sigma = self.mu.copy(), self.Sigma.copy()
        return b


def _prior_cov(grid, correlation_length, correlation_strength):
    '''Prior covariance. Default: exactly the K that generated the asteroid (L L^T).
    Passing correlation_length / correlation_strength builds a different prior, e.g.
    to test a belief whose correlation model doesn't match the truth.'''
    if correlation_length is None and correlation_strength is None:
        return grid.L @ grid.L.T
    return correlation_matrix(
        grid.D,
        config.CORRELATION_LENGTH if correlation_length is None else correlation_length,
        config.CORRELATION_STRENGTH if correlation_strength is None else correlation_strength)


class CorrelatedBelief(GaussianBelief):
    '''Full prior covariance: a reading at one site also informs its neighbors.'''

    def __init__(self, grid, correlation_length=None, correlation_strength=None):
        super().__init__(_prior_cov(grid, correlation_length, correlation_strength))


class IndependentBelief(GaussianBelief):
    '''Same prior variances, no correlation: a reading informs only its own site.'''

    def __init__(self, grid, correlation_length=None, correlation_strength=None):
        K = _prior_cov(grid, correlation_length, correlation_strength)
        super().__init__(np.diag(np.diag(K)))


def update_belief(belief, obs):
    '''belief_update hook for SarsaAgent'''
    return belief.update(obs)


# ----------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------
def run_checks():
    from asteroid import Asteroid, build_grid, generate_asteroids

    grid = build_grid()
    n = grid.n_sites
    rng = np.random.default_rng(0)
    kw = dict(radius=0.3, sigma_nadir=0.2, sigma_edge=0.6, space="latent")

    # 1. one observation matches Gaussian conditioning (eqs. 3.25-3.26)
    ast = Asteroid(0, grid)
    b = CorrelatedBelief(grid)
    K = b.Sigma.copy()
    obs = ast.observe(grid.sites[10], rng, **kw)
    b.update(obs)
    v = obs.sites
    B = K[np.ix_(v, v)] + np.diag(obs.sigmas ** 2)
    C = K[:, v]
    assert np.allclose(b.mu, C @ np.linalg.solve(B, obs.values))
    assert np.allclose(b.Sigma, K - C @ np.linalg.solve(B, C.T))

    # 2. batch update == one reading at a time
    b1, b2 = CorrelatedBelief(grid), CorrelatedBelief(grid)
    b1.update(obs)
    for k in range(len(v)):
        b2._update_readings(v[k:k + 1], obs.values[k:k + 1], obs.sigmas[k:k + 1])
    assert np.allclose(b1.mu, b2.mu) and np.allclose(b1.Sigma, b2.Sigma)

    # 3. independent belief only touches the sites in view
    bi = IndependentBelief(grid).update(obs)
    others = np.setdiff1d(np.arange(n), v)
    assert np.allclose(bi.mu[others], 0) and np.allclose(bi.var()[others], np.diag(K)[others])
    assert np.count_nonzero(bi.Sigma - np.diag(np.diag(bi.Sigma))) == 0

    # 4. calibration and the value of correlation, over many asteroids: look at a few
    #    random spots, then compare each belief's error on the sites it never saw directly
    z_scores, err_c, err_i = [], [], []
    for a in generate_asteroids(40, seed=1, grid=grid):
        bc, bind = CorrelatedBelief(grid), IndependentBelief(grid)
        seen = set()
        for c in rng.choice(n, 25, replace=False):
            o = a.observe(grid.sites[c], rng, **kw)
            bc.update(o)
            bind.update(o)
            seen.update(o.sites.tolist())
        z_scores.append((a.f - bc.mu) / bc.std())
        unseen = np.setdiff1d(np.arange(n), list(seen))
        err_c.append(np.mean((a.f[unseen] - bc.mu[unseen]) ** 2))
        err_i.append(np.mean((a.f[unseen] - bind.mu[unseen]) ** 2))
    zs = np.concatenate(z_scores)
    assert abs(zs.mean()) < 0.1 and abs(zs.std() - 1) < 0.1          # posterior is calibrated
    assert np.mean(err_c) < np.mean(err_i)                             # correlation helps off the track

    # 5. landing outcomes move the touchdown site the right way, and its neighbors with it
    bg, bb = CorrelatedBelief(grid), CorrelatedBelief(grid)
    bg.update(LandingResult(10, "good"))
    bb.update(LandingResult(10, "bad"))
    nb = grid.neighbors[10]
    assert bg.mu[10] > 0 > bb.mu[10]
    assert (bg.mu[nb] > 0).all() and (bb.mu[nb] < 0).all()
    assert bg.var()[10] < 1 and bb.var()[10] < 1
    P = bg.outcome_probs([10])[0]
    assert np.isclose(P.sum(), 1) and P[0] > CorrelatedBelief(grid).outcome_probs([10])[0][0]

    # 6. readouts
    assert np.allclose(CorrelatedBelief(grid).quality_mean(), 50)      # prior: q is 50 on average
    S = bc.sample_latent(4000, rng)
    assert np.allclose(S.mean(axis=0), bc.mu, atol=0.1)
    assert np.allclose(S.std(axis=0), bc.std(), rtol=0.1)
    cp = bc.copy()
    cp.update(a.observe(grid.sites[0], rng, **kw))
    assert not np.allclose(cp.Sigma, bc.Sigma)                          # copy is independent

    print("all checks passed "
          f"(unseen-site MSE: correlated {np.mean(err_c):.3f}, independent {np.mean(err_i):.3f})")


if __name__ == "__main__":
    run_checks()
