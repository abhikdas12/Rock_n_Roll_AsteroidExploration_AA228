from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

import config as cfg


# ---------
# Geometry
# ---------

def orbit_normal(inc_deg: float, raan_deg: float) -> np.ndarray:
    """Unit angular-momentum vector of a circular orbit, shape (3,)."""
    i, O = np.radians(inc_deg), np.radians(raan_deg)
    return np.array([np.sin(O) * np.sin(i), -np.cos(O) * np.sin(i), np.cos(i)])


def orbit_position(inc_deg: float, raan_deg: float, u: np.ndarray) -> np.ndarray:
    """Unit position vectors at argument of latitude u (rad), shape (3, len(u))."""
    i, O = np.radians(inc_deg), np.radians(raan_deg)
    u = np.atleast_1d(u)
    cu, su = np.cos(u), np.sin(u)
    x = np.cos(O) * cu - np.sin(O) * np.cos(i) * su
    y = np.sin(O) * cu + np.cos(O) * np.cos(i) * su
    z = np.sin(i) * su
    return np.vstack([x, y, z])


def _angle_grid(spec, name):
    """(min, max, step) in degrees, max inclusive, as in config."""
    if spec is None:
        raise ValueError(f"config.{name} is not set yet")
    lo, hi, step = spec
    return np.arange(lo, hi + step / 2, step, dtype=float)


# -------------
# Orbit catalog
# -------------

@dataclass(frozen=True, eq=False)
class Orbit:
    orbit_id: int
    inc_idx: int          # index into catalog.inclinations
    raan_idx: int         # index into catalog.raans
    inc_deg: float
    raan_deg: float
    normal: np.ndarray    # (3,)
    vecs: np.ndarray      # (3, n_track) ground-track unit vectors
    sites: np.ndarray     # (n_track,) site index below each track point

    def __len__(self) -> int:
        return self.vecs.shape[1]


class OrbitCatalog:
    """All orbits the spacecraft can occupy, on an (inclination, RAAN) grid.

    orbit_id = inc_idx * n_raan + raan_idx
    Inclination steps are clamped at the grid ends; RAAN steps wrap around.
    The asteroid is treated as non-rotating, so a ground track never changes.
    Ground-track points map to the nearest site (largest dot product), the same
    rule the notebook uses.
    """

    def __init__(self, grid, inclinations_deg=None, raans_deg=None, n_track=None):
        self.site_vecs = np.asarray(grid.sites, dtype=float)          # (n_sites, 3)
        self.inclinations = (_angle_grid(cfg.INCLINATIONS_DEG, "INCLINATIONS_DEG")
                             if inclinations_deg is None else np.asarray(inclinations_deg, float))
        self.raans = (_angle_grid(cfg.RAANS_DEG, "RAANS_DEG")
                      if raans_deg is None else np.asarray(raans_deg, float))
        n_track = cfg.N_TRACK_POINTS if n_track is None else n_track
        if n_track is None:
            raise ValueError("config.N_TRACK_POINTS is not set yet")
        self.n_track = int(n_track)
        self.n_inc, self.n_raan = len(self.inclinations), len(self.raans)
        self.n_sites = len(self.site_vecs)

        u = np.linspace(0.0, 2 * np.pi, self.n_track, endpoint=False)
        self.orbits: list[Orbit] = []
        for i, inc in enumerate(self.inclinations):
            for j, raan in enumerate(self.raans):
                vecs = orbit_position(inc, raan, u)                       # (3, n_track)
                sites = np.argmax(self.site_vecs @ vecs, axis=0)          # nearest site per track point
                self.orbits.append(Orbit(
                    orbit_id=len(self.orbits), inc_idx=i, raan_idx=j,
                    inc_deg=float(inc), raan_deg=float(raan),
                    normal=orbit_normal(inc, raan), vecs=vecs, sites=sites))

        self.site_to_orbits = self._build_site_to_orbits()

    def __getitem__(self, orbit_id: int) -> Orbit:
        return self.orbits[orbit_id]

    def __len__(self) -> int:
        return len(self.orbits)

    def orbit_id(self, inc_idx: int, raan_idx: int) -> int:
        return inc_idx * self.n_raan + raan_idx

    def neighbor(self, orbit_id: int, di: int, dO: int) -> int | None:
        """Adjacent orbit di steps in inclination and dO steps in RAAN, or None."""
        orb = self.orbits[orbit_id]
        i = orb.inc_idx + di
        if not 0 <= i < self.n_inc:
            return None
        if dO != 0 and self.n_raan == 1:
            return None
        return self.orbit_id(i, (orb.raan_idx + dO) % self.n_raan)

    def nearest_track_point(self, orbit_id: int, vec: np.ndarray) -> int:
        """Track index on orbit_id closest to the unit vector vec."""
        return int(np.argmax(vec @ self.orbits[orbit_id].vecs))

    def _build_site_to_orbits(self) -> dict[int, list[tuple[int, int]]]:
        """site -> [(orbit_id, track_idx)] for every ground track over that site;
        track_idx is the track point closest to the site centre."""
        table: dict[int, list[tuple[int, int]]] = {}
        for orb in self.orbits:
            for site in np.unique(orb.sites):
                ks = np.flatnonzero(orb.sites == site)
                k = int(ks[np.argmax(self.site_vecs[site] @ orb.vecs[:, ks])])
                table.setdefault(int(site), []).append((orb.orbit_id, k))
        return table

    def coverage(self) -> float:
        """Fraction of sites some ground track passes over (sanity check)."""
        return len(self.site_to_orbits) / self.n_sites


# -----------------
# Actions and state
# -----------------

class Mode(Enum):
    ORBIT = auto()
    LANDED = auto()
    TERMINAL = auto()


class ActionType(Enum):
    STAY = auto()          # ORBIT:  advance one step along the current ground track
    CHANGE_ORBIT = auto()  # ORBIT:  move to an adjacent orbit, arg = (di, dO) from ORBIT_STEPS
    LAND = auto()          # ORBIT:  attempt a landing on the site below
    TAKE_OFF = auto()      # LANDED: launch back into the orbit the landing came from (no arg)
    END_MISSION = auto()   # ORBIT or LANDED: end the mission and fly home
    TURN = auto()          # ORBIT, free flight only: rotate the velocity by arg degrees, then coast one step


# Actions that move the spacecraft to a new ground-track point; agent.step()
# takes an observation right after each one (Spacecraft.observe).


PROPAGATION_ACTIONS = frozenset({ActionType.STAY, ActionType.CHANGE_ORBIT, ActionType.TAKE_OFF,
                                 ActionType.TURN})


@dataclass(frozen=True)
class Action:
    type: ActionType
    arg: object = None


@dataclass(frozen=True)
class State:
    mode: Mode
    orbit_id: int | None       # None when landed or terminal
    track_idx: int | None
    site: int                  # site below (in orbit) or landed on
    dv_used: float = 0.0       # excludes the return reserve
    time: int = 0
    canisters_left: int = cfg.N_CANISTERS
    sample_value: float = 0.0  # cumulative sample collected
    crashed: bool = False
    prev_orbit_id: int | None = None   # orbit the last landing came from (TAKE_OFF returns to it)

    @property
    def sufficient(self) -> bool:
        return self.sample_value >= cfg.SAMPLE_THRESHOLD

    @property
    def terminal(self) -> bool:
        return self.mode == Mode.TERMINAL


# =============================================================================
# Spacecraft: what each action does on the current asteroid
# =============================================================================

class Spacecraft:
    """Holds the shared catalog plus the asteroid of the current episode.

    agent.step() dispatches with spacecraft.handlers[action.type](state, action);
    each handler returns (next_state, dv, info): the transition and the delta-v it
    spent. Rewards are computed from those by agent.reward (Euclid's reward model).
    After a propagation action (PROPAGATION_ACTIONS), agent.step() calls observe().
    """

    def __init__(self, catalog: OrbitCatalog, seed=None):
        self.cat = catalog
        self.rng = np.random.default_rng(seed)     # landing and sensor randomness, separate from generation
        self.ast = None
        self._plane_changes = {}                   # (orbit_id, (di, dO)) -> delta_v_plane_change result
        self.handlers = {
            ActionType.STAY: self.stay,
            ActionType.CHANGE_ORBIT: self.change_orbit,
            ActionType.LAND: self.land,
            ActionType.TAKE_OFF: self.take_off,
            ActionType.END_MISSION: self.end_mission,
        }

    def reset(self, asteroid, orbit_id: int | None = None, track_idx: int | None = None) -> State:
        """Arrive at asteroid; random starting orbit and position unless given."""
        self.ast = asteroid
        if orbit_id is None:
            orbit_id = int(self.rng.integers(len(self.cat)))
        orb = self.cat[orbit_id]
        if track_idx is None:
            track_idx = int(self.rng.integers(len(orb)))
        return State(Mode.ORBIT, orbit_id, track_idx, int(orb.sites[track_idx]))

    def legal_actions(self, s: State) -> list[Action]:
        """Actions allowed in s that the delta-v left (minus the reserve) can pay for."""
        if s.terminal:
            return []
        if s.mode == Mode.ORBIT:
            cands = [Action(ActionType.STAY)]
            cands += [Action(ActionType.CHANGE_ORBIT, tuple(d)) for d in cfg.ORBIT_STEPS
                      if self.cat.neighbor(s.orbit_id, *d) is not None]
            if s.canisters_left > 0:
                cands.append(Action(ActionType.LAND))
        else:  # LANDED
            cands = [Action(ActionType.TAKE_OFF)]       # back to the orbit the landing came from
        acts = [a for a in cands if self.affordable(s, a)]
        acts.append(Action(ActionType.END_MISSION))     # always possible, paid from the reserve
        return acts

    # ---- observation ----------------------------------------------------------

    def observe(self, s: State):
        """Noisy look at the sites in view of the current ground-track point (orbit only).
        Called by agent.step() after every propagation action, and once at the start."""
        if s.mode != Mode.ORBIT:
            return None
        center = self.cat[s.orbit_id].vecs[:, s.track_idx]
        return self.ast.observe(center, self.rng)

    # ---- delta-v -------------------------------------------------------------
    
    ## Input: mu (i used Bennu's) & r (radius of our orbit)
    ## Output speed [m/s]
    def circular_speed(self, r, mu=cfg.MU_BENNU):
        return np.sqrt(mu / r)


    ## This angle answers "How much do I turn", and determing how much fuel the burn costs
    ## INPUT: Inc and Raan of original orbit & target orbit
    ## OUTPT: theta: angle between 2 planes
    def plane_change_angle(self, inc1, raan1, inc2, raan2):
        n1, n2 = orbit_normal(inc1, raan1), orbit_normal(inc2, raan2)
        cos_theta = np.clip(n1 @ n2, -1.0, 1.0)   # clip guards against rounding just past +-1
        return np.degrees(np.arccos(cos_theta))


    ## This angle answers "where in my orbit do i turn"; determine when to do the burn
    # INPUT: Inclination and RAAN of old and new orbit
    # OUTPUT: degrees in float

    def burn_location(self, inc1, raan1, inc2, raan2):
        n1, n2 = orbit_normal(inc1, raan1), orbit_normal(inc2, raan2)
        line = np.cross(n1, n2)
        if np.linalg.norm(line) < 1e-12:
            return None
        O = np.radians(raan1)
        node = np.array([np.cos(O), np.sin(O), 0.0])
        perp = np.cross(n1, node)
        u = np.degrees(np.arctan2(line @ perp, line @ node)) % 360
        return u % 180


    ## This is the one you'll call! This combines all the functions related to delta_v
    # INPUT: inclination, RAAN, r, and mu
    # OUTPUT: dictionary (dict) of: dv [m/s], theta_deg (the turn angle,use for plotting), v (orbital speed), burn_u_deg (where to burn)
    def delta_v_plane_change(self, inc1, raan1, inc2, raan2, r, mu=cfg.MU_BENNU):
        v = self.circular_speed(r, mu)
        theta = self.plane_change_angle(inc1, raan1, inc2, raan2)
        dv = 2 * v * np.sin(np.radians(theta) / 2)
        return {
            "dv": dv,
            "theta_deg": theta,
            "v": v,
            "burn_u_deg": self.burn_location(inc1, raan1, inc2, raan2),
        }


    def plane_change(self, s: State, a: Action) -> dict:
        """delta_v_plane_change for a CHANGE_ORBIT from s's orbit to its neighbor.
        Depends only on the two orbits, so it is computed once per (orbit, move) and
        cached; build a new Spacecraft if ORBIT_RADIUS or MU_BENNU changes."""
        key = (s.orbit_id, a.arg)
        if key not in self._plane_changes:
            if cfg.ORBIT_RADIUS is None:
                raise ValueError("config.ORBIT_RADIUS is not set yet")
            old = self.cat[s.orbit_id]
            new = self.cat[self.cat.neighbor(s.orbit_id, *a.arg)]
            self._plane_changes[key] = self.delta_v_plane_change(
                old.inc_deg, old.raan_deg, new.inc_deg, new.raan_deg, cfg.ORBIT_RADIUS)
        return self._plane_changes[key]

    def delta_v(self, s: State, a: Action) -> float:
        """Delta-v for taking a in s: plane changes from delta_v_plane_change,
        landing and take-off from config, STAY free, END_MISSION paid from the reserve."""
        if a.type == ActionType.CHANGE_ORBIT:
            return float(self.plane_change(s, a)["dv"])
        if a.type == ActionType.LAND:
            return float(cfg.LAND_DV)
        if a.type == ActionType.TAKE_OFF:
            return float(cfg.TAKEOFF_DV)
        # NEW (take-off accounting): RETURN_RESERVE covers the trip home from orbit, so ending
        # the mission from the surface first pays to take off, like every free-flight landing does
        if a.type == ActionType.END_MISSION and s.mode == Mode.LANDED:
            return float(cfg.TAKEOFF_DV)
        # END NEW
        return 0.0                                       # STAY; END_MISSION from orbit uses RETURN_RESERVE

    def affordable(self, s: State, a: Action) -> bool:
        dv = self.delta_v(s, a)
        if a.type == ActionType.LAND:                    # NEW (take-off accounting): keep the
            dv += cfg.TAKEOFF_DV                         # take-off after the landing affordable
        return s.dv_used + dv <= cfg.DV_BUDGET - cfg.RETURN_RESERVE

    # ---- action handlers ----------------------------------------------------

    def stay(self, s: State, a: Action):
        orb = self.cat[s.orbit_id]
        k = (s.track_idx + 1) % len(orb)
        dv = self.delta_v(s, a)
        s2 = replace(s, track_idx=k, site=int(orb.sites[k]),
                     dv_used=s.dv_used + dv, time=s.time + 1)
        return s2, dv, {"event": "stay", "site_below": s2.site}

    def change_orbit(self, s: State, a: Action):
        burn = self.plane_change(s, a)
        dv = float(burn["dv"])
        new_id = self.cat.neighbor(s.orbit_id, *a.arg)
        here = self.cat[s.orbit_id].vecs[:, s.track_idx]
        new = self.cat[new_id]
        # enter the new orbit at the closest track point, then advance one step
        k = (self.cat.nearest_track_point(new_id, here) + 1) % len(new)
        s2 = replace(s, orbit_id=new_id, track_idx=k, site=int(new.sites[k]),
                     dv_used=s.dv_used + dv, time=s.time + 1)
        return s2, dv, {"event": "change_orbit", "site_below": s2.site,
                        "plane_change_deg": burn["theta_deg"], "burn_u_deg": burn["burn_u_deg"]}

    def touchdown(self, target: int) -> int:
        """Target site w.p. P_LAND_ON_TARGET, else one of its nearest neighbors uniformly."""
        if self.rng.random() < cfg.P_LAND_ON_TARGET:
            return target
        return int(self.rng.choice(self.ast.neighbors[target]))

    def land(self, s: State, a: Action):
        dv = self.delta_v(s, a)
        target = s.site
        site = self.touchdown(target)
        outcome = self.ast.sample_outcome(site, self.rng)
        info = {"event": "land", "target": target, "touchdown": site, "outcome": outcome}

        base = replace(s, orbit_id=None, track_idx=None, site=site, prev_orbit_id=s.orbit_id,
                       dv_used=s.dv_used + dv, time=s.time + 1,
                       canisters_left=s.canisters_left - 1)

        if outcome == "bad":
            info["event"] = "crash"
            return replace(base, mode=Mode.TERMINAL, crashed=True), dv, info

        s2 = replace(base, mode=Mode.LANDED, sample_value=s.sample_value + cfg.SAMPLE_VALUE[outcome])
        if s2.canisters_left == 0 and not s2.sufficient:
            info["event"] = "out_of_canisters"
            return replace(s2, mode=Mode.TERMINAL), dv, info
        return s2, dv, info

    def take_off(self, s: State, a: Action):
        dv = self.delta_v(s, a)
        # back to the orbit the landing came from, at its track point closest to the
        # touchdown site (dispersion can put the touchdown off that orbit's ground track)
        oid = s.prev_orbit_id
        k = self.cat.nearest_track_point(oid, self.cat.site_vecs[s.site])
        s2 = replace(s, mode=Mode.ORBIT, orbit_id=oid, track_idx=k,
                     site=int(self.cat[oid].sites[k]),
                     dv_used=s.dv_used + dv, time=s.time + 1)
        return s2, dv, {"event": "take_off", "site_below": s2.site}

    def end_mission(self, s: State, a: Action):
        dv = self.delta_v(s, a)                          # NEW (take-off accounting): take-off if landed
        s2 = replace(s, mode=Mode.TERMINAL, orbit_id=None, track_idx=None, time=s.time + 1,
                     dv_used=s.dv_used + dv)
        return s2, dv, {"event": "end_mission", "sufficient": s.sufficient,
                        "sample_value": s.sample_value}


# =============================================================================
# Free flight: the RL agent's spacecraft
# =============================================================================
# The catalog spacecraft above can only move between grid orbits, which is what
# ETC needs. The RL agent instead turns by any multiple of TURN_STEP_DEG, which
# lands on orbits that are not in the catalog, so its orbit is stored directly:
#     n  unit orbit normal (angular momentum direction)
#     p  unit position on the orbit
#     t = n x p  direction of motion
# One time step coasts 360 / N_TRACK_POINTS degrees along the orbit. A turn by
# theta rotates the velocity about p; the new orbit still passes through p.
# Sign convention: positive theta turns the velocity toward n (to the left when
# looking down on the orbit from above its normal).

def _unit(v):
    return v / np.linalg.norm(v)


def coast(n, p, angle):
    """Position after moving `angle` rad along the orbit with normal n."""
    return np.cos(angle) * p + np.sin(angle) * np.cross(n, p)


def turn_normal(n, p, theta):
    """Normal of the orbit through p after rotating the velocity by theta rad.
    t' = cos(theta) t + sin(theta) n  gives  n' = p x t' = cos(theta) n - sin(theta) t."""
    t = np.cross(n, p)
    return _unit(np.cos(theta) * n - np.sin(theta) * t)


def normal_to_inc_raan(n):
    """Inverse of orbit_normal: (inclination, RAAN) in degrees for a unit normal."""
    inc = np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))
    raan = np.degrees(np.arctan2(n[0], -n[1])) % 360
    return inc, raan


def turn_angles():
    """Heading changes TURN may use, in degrees: +-TURN_STEP_DEG ... +-TURN_MAX_DEG (0 is STAY)."""
    k = int(round(cfg.TURN_MAX_DEG / cfg.TURN_STEP_DEG))
    return tuple(round(j * cfg.TURN_STEP_DEG, 9) for j in range(-k, k + 1) if j != 0)


@dataclass(frozen=True)
class FreeState:
    mode: Mode
    normal: tuple | None       # orbit normal (3 floats); None when landed or terminal
    pos: tuple | None          # position on the orbit (3 floats); None when landed or terminal
    site: int                  # site below (in orbit) or landed on
    dv_used: float = 0.0       # excludes the return reserve
    time: int = 0
    canisters_left: int = cfg.N_CANISTERS
    sample_value: float = 0.0  # cumulative sample collected
    crashed: bool = False
    prev_normal: tuple | None = None   # orbit the last landing came from (TAKE_OFF returns to it)

    @property
    def sufficient(self) -> bool:
        return self.sample_value >= cfg.SAMPLE_THRESHOLD

    @property
    def terminal(self) -> bool:
        return self.mode == Mode.TERMINAL

    @property
    def n(self) -> np.ndarray:
        return np.array(self.normal)

    @property
    def p(self) -> np.ndarray:
        return np.array(self.pos)


class FreeSpacecraft(Spacecraft):
    """Spacecraft on free orbits, for the RL agent. Same interface as Spacecraft
    (reset, legal_actions, handlers, observe, delta_v, affordable), so agent.step()
    and run_episode() work unchanged. Actions: STAY, TURN(theta), LAND, TAKE_OFF,
    END_MISSION. Landing, dispersion and Euclid's delta-v helpers are inherited."""

    def __init__(self, grid, seed=None):
        super().__init__(catalog=None, seed=seed)
        if cfg.N_TRACK_POINTS is None:
            raise ValueError("config.N_TRACK_POINTS is not set yet (it sets the coast step)")
        self.site_vecs = np.asarray(grid.sites, dtype=float)
        self.step_rad = 2 * np.pi / cfg.N_TRACK_POINTS
        self.turn_angles = turn_angles()
        self._turn_dv = {}                         # |theta| -> delta-v, from delta_v_plane_change
        self.handlers = {
            ActionType.STAY: self.stay,
            ActionType.TURN: self.turn,
            ActionType.LAND: self.land,
            ActionType.TAKE_OFF: self.take_off,
            ActionType.END_MISSION: self.end_mission,
        }

    def nearest_site(self, p) -> int:
        return int(np.argmax(self.site_vecs @ p))

    def reset(self, asteroid, normal=None, pos=None) -> FreeState:
        """Arrive at asteroid on a random orbit (uniform normal, uniform position) unless given."""
        self.ast = asteroid
        n = _unit(self.rng.standard_normal(3)) if normal is None else _unit(np.asarray(normal, float))
        if pos is None:
            v = self.rng.standard_normal(3)
            p = _unit(v - (v @ n) * n)
        else:
            p = _unit(np.asarray(pos, float))
        return FreeState(Mode.ORBIT, tuple(n), tuple(p), self.nearest_site(p))

    def legal_actions(self, s: FreeState) -> list[Action]:
        if s.terminal:
            return []
        if s.mode == Mode.ORBIT:
            cands = [Action(ActionType.STAY)]
            cands += [Action(ActionType.TURN, th) for th in self.turn_angles]
            if s.canisters_left > 0:
                cands.append(Action(ActionType.LAND))
        else:  # LANDED
            cands = [Action(ActionType.TAKE_OFF)]
        acts = [a for a in cands if self.affordable(s, a)]
        acts.append(Action(ActionType.END_MISSION))     # always possible, paid from the reserve
        return acts

    def observe(self, s: FreeState):
        if s.mode != Mode.ORBIT:
            return None
        return self.ast.observe(s.p, self.rng)

    # ---- delta-v -------------------------------------------------------------

    def turn_dv(self, theta_deg: float) -> float:
        """Delta-v of rotating the velocity by theta_deg at constant speed. Computed with
        Euclid's delta_v_plane_change on a reference pair of orbits whose planes differ by
        |theta| (2 v sin(|theta| / 2)); depends only on |theta|, so it is cached."""
        key = abs(float(theta_deg))
        if key not in self._turn_dv:
            if cfg.ORBIT_RADIUS is None:
                raise ValueError("config.ORBIT_RADIUS is not set yet")
            self._turn_dv[key] = float(self.delta_v_plane_change(
                90.0, 0.0, 90.0 - key, 0.0, cfg.ORBIT_RADIUS)["dv"])
        return self._turn_dv[key]

    def delta_v(self, s: FreeState, a: Action) -> float:
        if a.type == ActionType.TURN:
            return self.turn_dv(a.arg)
        if a.type == ActionType.LAND:
            return float(cfg.LAND_DV)
        if a.type == ActionType.TAKE_OFF:
            return float(cfg.TAKEOFF_DV)
        # NEW (take-off accounting): RETURN_RESERVE covers the trip home from orbit, so ending
        # the mission from the surface first pays to take off, like every free-flight landing does
        if a.type == ActionType.END_MISSION and s.mode == Mode.LANDED:
            return float(cfg.TAKEOFF_DV)
        # END NEW
        return 0.0                                       # STAY; END_MISSION from orbit uses RETURN_RESERVE

    def site_bearings(self, s: FreeState):
        """For every site: the heading change (rad, signed like TURN) that points the
        velocity straight at it, and its arc distance from the spacecraft (rad).
        The site directly below gets bearing 0."""
        p, n = s.p, s.n
        t = np.cross(n, p)
        d = self.site_vecs - np.outer(self.site_vecs @ p, p)   # directions toward each site, in the tangent plane
        bearing = np.arctan2(d @ n, d @ t)
        bearing[np.linalg.norm(d, axis=1) < 1e-9] = 0.0
        arc = np.arccos(np.clip(self.site_vecs @ p, -1.0, 1.0))
        return bearing, arc

    def reach_dv(self, s: FreeState) -> np.ndarray:
        """Delta-v to aim at each site with a single turn, 2 v sin(|bearing| / 2).
        (Sites beyond TURN_MAX_DEG need several turns; this is then a lower bound.)"""
        bearing, _ = self.site_bearings(s)
        v = self.circular_speed(cfg.ORBIT_RADIUS)
        return 2 * v * np.sin(np.abs(bearing) / 2)

    # ---- action handlers ----------------------------------------------------

    def stay(self, s: FreeState, a: Action):
        p2 = coast(s.n, s.p, self.step_rad)
        s2 = replace(s, pos=tuple(p2), site=self.nearest_site(p2), time=s.time + 1)
        return s2, 0.0, {"event": "stay", "site_below": s2.site}

    def turn(self, s: FreeState, a: Action):
        dv = self.delta_v(s, a)
        n2 = turn_normal(s.n, s.p, np.radians(a.arg))
        p2 = coast(n2, s.p, self.step_rad)               # time passes during the maneuver
        s2 = replace(s, normal=tuple(n2), pos=tuple(p2), site=self.nearest_site(p2),
                     dv_used=s.dv_used + dv, time=s.time + 1)
        return s2, dv, {"event": "turn", "turn_deg": a.arg, "site_below": s2.site}

    def land(self, s: FreeState, a: Action):
        dv = self.delta_v(s, a)
        target = s.site
        site = self.touchdown(target)
        outcome = self.ast.sample_outcome(site, self.rng)
        info = {"event": "land", "target": target, "touchdown": site, "outcome": outcome}

        base = replace(s, normal=None, pos=None, site=site, prev_normal=s.normal,
                       dv_used=s.dv_used + dv, time=s.time + 1,
                       canisters_left=s.canisters_left - 1)
        if outcome == "bad":
            info["event"] = "crash"
            return replace(base, mode=Mode.TERMINAL, crashed=True), dv, info

        s2 = replace(base, mode=Mode.LANDED, sample_value=s.sample_value + cfg.SAMPLE_VALUE[outcome])
        if s2.canisters_left == 0 and not s2.sufficient:
            info["event"] = "out_of_canisters"
            return replace(s2, mode=Mode.TERMINAL), dv, info
        return s2, dv, info

    def take_off(self, s: FreeState, a: Action):
        """Back into the orbit the landing came from, at its point closest to the touchdown site."""
        dv = self.delta_v(s, a)
        n = np.array(s.prev_normal)
        v = self.site_vecs[s.site]
        w = v - (v @ n) * n                              # touchdown site projected onto that orbit plane
        if np.linalg.norm(w) < 1e-9:                     # site at the orbit's pole: any point on the orbit
            w = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
        p = _unit(w)
        s2 = replace(s, mode=Mode.ORBIT, normal=tuple(n), pos=tuple(p), site=self.nearest_site(p),
                     dv_used=s.dv_used + dv, time=s.time + 1)
        return s2, dv, {"event": "take_off", "site_below": s2.site}

    def end_mission(self, s: FreeState, a: Action):
        dv = self.delta_v(s, a)                          # NEW (take-off accounting): take-off if landed
        s2 = replace(s, mode=Mode.TERMINAL, normal=None, pos=None, time=s.time + 1,
                     dv_used=s.dv_used + dv)
        return s2, dv, {"event": "end_mission", "sufficient": s.sufficient,
                        "sample_value": s.sample_value}
