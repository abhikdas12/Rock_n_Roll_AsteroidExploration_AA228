"""
Ported from Random_Asteroid.ipynb cells 2-5 (plus nearest_neighbors from cell 6).
Parameters now come from config.py and are passed in as arguments instead of
being read from module globals.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

import config


def fibonacci_sphere(n):
    '''returns n roughly evenly spaced unit vectors on a sphere'''
    golden_angle = np.pi * (3 - np.sqrt(5)) # longitude step between points

    sites = np.zeros((n, 3)) # Create empty coordinate rows

    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n  # heights evenly spaced from +1 (north) to -1 (south)
        rho = np.sqrt(1 - z**2)    # radius of the latitude circle at height z
        phi = i * golden_angle     # longitude: rotate by the golden angle each step; the point lies on the unit sphere
        sites[i] = (rho*np.cos(phi), rho*np.sin(phi), z)  # cylindrical to cartesian
    return sites                   # shape (n, 3)


def geodesic_distances(sites):
    '''great-circle angle between each pair of sites'''
    D = np.arccos(np.clip(sites @ sites.T, -1, 1))  # dot products = cos(angle), clip prevent rounding past +/-1
    return D                   # shape (n, n), radians, roughly 0 on the diagonal


def nearest_neighbors(D, k=config.N_LANDING_NEIGHBORS):
    '''indices of the k closest sites to each site, shape (n, k)'''
    return np.argsort(D, axis=1)[:, 1:k+1]  # column 0 is the site itself, so skip it


def correlation_matrix(D,
                       correlation_length=config.CORRELATION_LENGTH,
                       correlation_strength=config.CORRELATION_STRENGTH):
    '''Takes geodesic distances D(n, n),
    returns correlation matrix'''
    chord = 2 * np.sin(D / 2)         # straight-line distance between sites (good approximation for correlation between neighbors)
    C = np.exp(-1*chord**2 / (2 * correlation_length**2))   # for a smooth kernel, C=1 at distance 0 and decays as you move out
    K = correlation_strength * C + (1 - correlation_strength) * np.eye(len(D))  # blends smooth gaussian with random noise, allowing for random good/bad outlier sites
    return K


def cholesky_factor(K, nonzero=config.CHOLESKY_NONZERO):
    '''Cholesky gives us L such that K = L L^T, needs eigenvalues > 0'''
    return np.linalg.cholesky(K + nonzero * np.eye(len(K)))


def sample_latent(L, rng):
    '''Takes L, the Cholesky factor of K, and rng, a numpy random number generator.
    returns the latent field f ~ N(0, K), shape (n)'''
    z = rng.standard_normal(L.shape[0]) # n independent N(0, 1) draws, one per site
    return L @ z                        # Turns n random qs into n correlated ones, cov(f) = L L^T = K


def latent_to_quality(f):
    '''q = 100 * Phi(f): N(0, 1) -> uniform(0, 1) -> scaled to 0-100'''
    return 100 * norm.cdf(f)


def sample_quality(L, rng):
    '''Takes L, the Cholesky factor of K, and rng, a numpy random number generator.
    returns quality score'''
    return latent_to_quality(sample_latent(L, rng))   # shape (n)


def outcome_probs(q, outcome_anchors=config.OUTCOME_ANCHORS):
    '''Takes q, the scalar or array of qualities (0-100),
    returns probability distribution of the landing outcomes'''
    anchor_q = np.array([a[0] for a in outcome_anchors])  # anchor qualities, ex: [0, 50, 100]
    anchor_p = np.array([a[1] for a in outcome_anchors])  # anchor probabilities, shape: (n_anchors, 3)
    p = np.zeros(np.shape(q) + (3,))                      # output: q's shape plus one axis for the 3 outcomes
    for j in range(3):                                    # loop through outcome columns
        p[..., j] = np.interp(q, anchor_q, anchor_p[:,j]) # piecewise-linear between anchors
    return p


#-----------------
# Grid data object
#-----------------
# holds all sites, geodesic distances, and correlation factors containing truth of grid
@dataclass(frozen=True)
class Grid:
    sites: np.ndarray       # (n, 3) unit vectors
    D: np.ndarray           # (n, n) geodesic distances, rad
    L: np.ndarray           # (n, n) Cholesky factor of the correlation matrix
    neighbors: np.ndarray   # (n, k) nearest-neighbor indices, for landing dispersion

    @property
    def n_sites(self):
        return len(self.sites)


def build_grid(n_sites=config.N_SITES,
               correlation_length=config.CORRELATION_LENGTH,
               correlation_strength=config.CORRELATION_STRENGTH,
               k_neighbors=config.N_LANDING_NEIGHBORS):
    '''builds the grid, distances, Cholesky factor (the expensive step) and neighbor table'''
    sites = fibonacci_sphere(n_sites)
    D = geodesic_distances(sites)
    L = cholesky_factor(correlation_matrix(D, correlation_length, correlation_strength))
    return Grid(sites, D, L, nearest_neighbors(D, k_neighbors))
    # Note: we store neighbors because we reference this A LOT during sensor measurements

# -----------------------
# Observations (sensor model)
# -----------------------
@dataclass(frozen=True)
class Observation:
    '''One noisy look at the sites in the field of view.
    The sensor model is known to the agent, so the noise std of each reading is included.'''
    sites: np.ndarray       # (m,) site indices in view
    values: np.ndarray      # (m,) noisy readings, in units of `space`
    sigmas: np.ndarray      # (m,) noise std of each reading
    offsets: np.ndarray     # (m,) angle from the center of the view (off-nadir), rad
    space: str              # "latent" (readings of f) or "quality" (readings of q)


@dataclass(frozen=True)
class LandingResult:
    '''What a landing reveals: the outcome drawn at the touchdown site.'''
    site: int               # touchdown site (may differ from the target, by dispersion)
    outcome: str            # one of config.OUTCOMES


def sites_in_view(sites, center_vec, radius):
    '''Indices and off-nadir angles of the sites within `radius` (rad) of center_vec.
    The nearest site is always included, so a tiny radius still sees the site below.'''
    angles = np.arccos(np.clip(sites @ center_vec, -1, 1))   # (n,) angle from the view center
    idx = np.flatnonzero(angles <= radius)
    if idx.size == 0:
        idx = np.array([int(np.argmin(angles))])
    return idx, angles[idx]


def noise_sigma(offsets, radius, sigma_nadir, sigma_edge):
    '''Noise std grows linearly from sigma_nadir at the center to sigma_edge at the edge
    of the view (held at sigma_edge past it, e.g. the forced nearest site).'''
    frac = np.clip(offsets / radius, 0.0, 1.0) if radius > 0 else np.ones_like(offsets)
    return sigma_nadir + (sigma_edge - sigma_nadir) * frac


# -----------------------------------------------
# Generating Asteroid object from builder methods
# -----------------------------------------------
class Asteroid:
    def __init__(self, seed=None, grid=None, outcome_anchors=config.OUTCOME_ANCHORS):
        self.rng = np.random.default_rng(seed) # Asteroid's random generator
        if grid is None:                       # if no grid given, build it
            grid = build_grid()
        self.grid = grid
        self.sites = grid.sites                # site locations
        self.D = grid.D                        # site-to-site distances
        self.neighbors = grid.neighbors        # (n, k) nearest neighbors of each site
        self.f = sample_latent(grid.L, self.rng)         # hidden latent field, f ~ N(0, K)
        self.q = latent_to_quality(self.f)               # hidden quality, 0-100
        self.probs = outcome_probs(self.q, outcome_anchors)  # (n, 3): P(good), P(mid), P(bad)

    def observe(self, center_vec, rng=None, radius=None, sigma_nadir=None,
                sigma_edge=None, space=None):
        '''Noisy reading of every site within `radius` of center_vec (a unit vector,
        normally the spacecraft's current ground-track point).
        reading = truth + N(0, sigma^2), with sigma growing linearly with the
        off-nadir angle; fresh noise on every call, so repeat passes add information.
        Truth is f (space "latent") or q (space "quality"); readings are not clipped,
        so the noise stays exactly Gaussian.
        Defaults come from config.OBS_*. Pass the spacecraft's rng to keep sensor
        noise separate from asteroid generation.'''
        rng = self.rng if rng is None else rng
        radius = config.OBS_RADIUS if radius is None else radius
        sigma_nadir = config.OBS_SIGMA_NADIR if sigma_nadir is None else sigma_nadir
        sigma_edge = config.OBS_SIGMA_EDGE if sigma_edge is None else sigma_edge
        space = config.OBS_SPACE if space is None else space
        if None in (radius, sigma_nadir, sigma_edge):
            raise ValueError("config.OBS_RADIUS / OBS_SIGMA_NADIR / OBS_SIGMA_EDGE are not set yet")
        if space not in ("latent", "quality"):
            raise ValueError(f"unknown observation space {space!r}")

        center_vec = np.asarray(center_vec, dtype=float)
        center_vec = center_vec / np.linalg.norm(center_vec)
        idx, offsets = sites_in_view(self.sites, center_vec, radius)
        sigmas = noise_sigma(offsets, radius, sigma_nadir, sigma_edge)
        truth = self.f[idx] if space == "latent" else self.q[idx]
        values = truth + sigmas * rng.standard_normal(len(idx))
        return Observation(idx, values, sigmas, offsets, space)


    def sample_outcome(self, site, rng=None):
        '''draws a landing outcome at a site from its outcome distribution.
        returns one of config.OUTCOMES. Pass the environment's rng to keep
        landing randomness separate from asteroid generation.'''
        rng = self.rng if rng is None else rng
        j = rng.choice(len(config.OUTCOMES), p=self.probs[site])
        return config.OUTCOMES[j]


def generate_asteroids(n_asteroids, seed=None, grid=None):  # generates n asteroids
    if grid is None:
        grid = build_grid()                                  # grid depends only on config, build once
    seeds = np.random.SeedSequence(seed).spawn(n_asteroids)  # independent, reproducible child seeds
    return [Asteroid(s, grid) for s in seeds]                # only q differs between asteroids


# -----------------------
# Numerical sanity checks
# -----------------------
def run_checks():
    grid = build_grid()
    n = grid.n_sites
    assert grid.sites.shape == (n, 3)
    assert np.allclose(np.linalg.norm(grid.sites, axis=1), 1)  # every site on the unit sphere
    assert np.allclose(grid.D, grid.D.T)                       # distances are symmetric
    assert grid.D[~np.eye(n, dtype=bool)].min() > 0            # no duplicate sites
    assert grid.neighbors.shape == (n, config.N_LANDING_NEIGHBORS)
    assert not (grid.neighbors == np.arange(n)[:, None]).any() # a site is never its own neighbor

    P = outcome_probs(np.linspace(0, 100, 101))
    assert np.allclose(P.sum(axis=1), 1)                       # each row is a distribution
    for q_a, p_a in config.OUTCOME_ANCHORS:                    # exact at every anchor
        assert np.allclose(outcome_probs(q_a), p_a)

    assert np.array_equal(Asteroid(0, grid).q, Asteroid(0, grid).q)      # same seed, same asteroid
    assert not np.array_equal(Asteroid(0, grid).q, Asteroid(1, grid).q)  # different seed, different asteroid

    Q = np.stack([a.q for a in generate_asteroids(200, seed=1, grid=grid)])
    assert (Q >= 0).all() and (Q <= 100).all()

    ast = Asteroid(0, grid)
    assert ast.sample_outcome(0) in config.OUTCOMES
    assert np.allclose(ast.q, latent_to_quality(ast.f))       # q and f describe the same truth

    # observations: right sites, unbiased, noise std matches the sensor model
    rng = np.random.default_rng(0)
    center = grid.sites[0]
    obs = [ast.observe(center, rng, radius=0.3, sigma_nadir=0.1, sigma_edge=0.5, space="latent")
           for _ in range(4000)]
    o = obs[0]
    assert 0 in o.sites and (o.offsets <= 0.3).all()          # site below is in view, all within the radius
    assert np.all(np.diff(o.sigmas[np.argsort(o.offsets)]) >= -1e-12)   # noise grows off-nadir
    V = np.stack([x.values for x in obs])
    assert np.allclose(V.mean(axis=0), ast.f[o.sites], atol=0.05)
    assert np.allclose(V.std(axis=0), o.sigmas, rtol=0.1)
    tiny = ast.observe(center, rng, radius=1e-6, sigma_nadir=0.1, sigma_edge=0.5)
    assert list(tiny.sites) == [0]                            # nearest site always seen
    print("all checks passed")


if __name__ == "__main__":
    run_checks()
