#!/usr/bin/env python
"""Green's-function audit of Atlantic teleconnections in the ACE2-ERA5 emulator.

Paired simulations with SST anomalies of +A and -A over an Atlantic patch
give a linear response per kelvin, R = (X(+A) - X(-A)) / (2A).

Commands (each accepts --config FILE and --patches p11,p13):
    write-config, check, atlas, box-responses, field-significance,
    gridpoint-fdr, propagation, download-observations,
    observational-benchmark
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import math
import shutil
import string
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy import stats


DEFAULT_CONFIG = r"""

ace2:
  checkpoint_dir: ~/ace2/ACE2-ERA5
  checkpoint_file: ace2_era5_ckpt.tar
  template_config: inference_config.yaml
  initial_condition: initial_conditions/ic_2020.nc
  forcing_file: forcing_data/forcing_2020.nc
  start_time: "2020-01-01T00:00:00"
  timestep_hours: 6
  command: ["python", "-m", "fme.ace.inference"]

paths:
  runs_dir: ~/ace2/runs          # raw model output (cleaned after each run)
  cache_dir: ~/ace2/cache        # perturbed forcing / initial-condition files
  results_dir: ~/ace2/results    # derived fields, tables and figures
  observations_dir: ~/ace2/observations

storage:
  check_paths: ["~"]
  min_free_gb: 20
  keep_files: [monthly_mean_predictions.nc, daily_means.nc, inference.log, DONE]
  delete_forcing_cache_after_patch: true

variables: [PRATEsfc, TMP2m, PRESsfc, h500, UGRD10m, VGRD10m]

perturbation:
  amplitude_k: 2.0                       # paired runs use +A and -A
  sst_variable: surface_temperature
  ocean_fraction_variable: ocean_fraction
  sea_ice_fraction_variable: sea_ice_fraction
  lat_span_deg: 20.0
  lon_span_deg: 30.0
  taper_deg: 0.0

ensemble:
  variable: air_temperature_7
  latitude: -55.0
  amplitude_k: 1.0e-3
  n_controls: 8

atlas:
  n_years: 1
  n_members: 2
  seasons:
    FM: [2, 3]
    AMJ: [4, 5, 6]
    JAS: [7, 8, 9]
    OND: [10, 11, 12]
  t_threshold: 3.0
  fdr_q: 0.10
  dry_season_mm_day: 0.5
  remote_distance_deg: 30.0
  max_null_samples: 5000

propagation:
  n_days: 60
  members: 6
  variables: [PRESsfc, PRATEsfc]
  band_lat: [-10.0, 10.0]
  final_window_days: [30, 60]
  arrival_fraction: 0.5
  smoothing_days: 5
  member_correlation_threshold: 0.9

observations:
  period: [1979, 2025]
  sst_file: sst.mnmean.nc                  # NOAA ERSST v5
  precip_file: precip.mon.mean.nc          # GPCP v2.3
  pressure_file: era5_surface_pressure_monthly.nc
  pressure_control_file: slp.mon.mean.nc   # NCEP/NCAR, used as a control
  nino34: {lat: [-5.0, 5.0], lon: [-170.0, -120.0]}
  pattern_domain: {lat: [-30.0, 30.0], lon: [-180.0, 180.0]}

patches:
  p02: {lat: 45.0, lon: -45.0}
  p03: {lat: 45.0, lon: -30.0}
  p04: {lat: 45.0, lon: -15.0}
  p06: {lat: 30.0, lon: -45.0}
  p08: {lat: 15.0, lon: -55.0}
  p11: {lat: 0.0, lon: -35.0}
  p13: {lat: 0.0, lon: -5.0}
  p15: {lat: -15.0, lon: -15.0}
  p16: {lat: -15.0, lon: 0.0}
  p17: {lat: -30.0, lon: -40.0}
  p18: {lat: -30.0, lon: -20.0}

regions:
  gulf_of_guinea:   {lat: [-5.0, 5.0],   lon: [-20.0, 10.0]}
  guinea_coast:     {lat: [4.0, 10.0],   lon: [-15.0, 10.0]}
  sahel:            {lat: [10.0, 20.0],  lon: [-20.0, 20.0]}
  morocco:          {lat: [28.0, 36.0],  lon: [-13.0, -1.0]}
  iberia:           {lat: [36.0, 44.0],  lon: [-10.0, 3.0]}
  western_europe:   {lat: [43.0, 55.0],  lon: [-5.0, 15.0]}
  northeast_brazil: {lat: [-12.0, -2.0], lon: [-45.0, -35.0]}
  amazon:           {lat: [-10.0, 5.0],  lon: [-70.0, -50.0]}
  caribbean:        {lat: [10.0, 25.0],  lon: [-85.0, -60.0]}
  africa:           {lat: [-10.0, 10.0], lon: [10.0, 40.0]}
  indian_ocean:     {lat: [-10.0, 10.0], lon: [50.0, 90.0]}
  east_pacific:     {lat: [-10.0, 10.0], lon: [-150.0, -90.0]}

propagation_regions: [africa, indian_ocean, east_pacific, amazon]

benchmarks:
  - {patch: p11, season: FM, field: pressure, regions: [africa, indian_ocean, east_pacific]}
  - {patch: p13, season: JAS, field: precip, regions: [gulf_of_guinea, guinea_coast, sahel]}
"""

@dataclass(frozen=True)
class Box:
    """Latitude/longitude box. Longitudes are east, in [-180, 180]."""

    name: str
    lat: tuple[float, float]
    lon: tuple[float, float]


@dataclass(frozen=True)
class Patch:
    """Rectangular SST source patch centred on (lat, lon)."""

    name: str
    lat: float
    lon: float
    lat_span: float
    lon_span: float

    @property
    def box(self) -> Box:
        return Box(
            self.name,
            (self.lat - self.lat_span / 2, self.lat + self.lat_span / 2),
            (self.lon - self.lon_span / 2, self.lon + self.lon_span / 2),
        )


class Config:
    """Thin wrapper around the YAML experiment file."""

    def __init__(self, raw: dict[str, Any], source: Path | None = None):
        self.raw = raw
        self.source = source
        self._validate()

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f), path)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, key: str) -> Path:
        """Expanded path from the ``paths`` section."""
        return Path(self.raw["paths"][key]).expanduser()

    @property
    def ace2_dir(self) -> Path:
        return Path(self.raw["ace2"]["checkpoint_dir"]).expanduser()

    @property
    def amplitude(self) -> float:
        return float(self.raw["perturbation"]["amplitude_k"])

    @property
    def variables(self) -> list[str]:
        return list(self.raw["variables"])

    @property
    def seasons(self) -> dict[str, list[int]]:
        return {k: list(v) for k, v in self.raw["atlas"]["seasons"].items()}

    @property
    def patches(self) -> dict[str, Patch]:
        p = self.raw["perturbation"]
        return {
            name: Patch(name, float(v["lat"]), float(v["lon"]),
                        float(p["lat_span_deg"]), float(p["lon_span_deg"]))
            for name, v in self.raw["patches"].items()
        }

    @property
    def regions(self) -> dict[str, Box]:
        return {
            name: Box(name, tuple(v["lat"]), tuple(v["lon"]))
            for name, v in self.raw["regions"].items()
        }

    def select_patches(self, names: str | None) -> list[Patch]:
        patches = self.patches
        if not names:
            return list(patches.values())
        wanted = [n.strip() for n in names.split(",") if n.strip()]
        unknown = [n for n in wanted if n not in patches]
        if unknown:
            raise KeyError(f"Unknown patch(es): {unknown}. Defined: {sorted(patches)}")
        return [patches[n] for n in wanted]

    def _validate(self) -> None:
        required = ["ace2", "paths", "variables", "perturbation", "ensemble",
                    "atlas", "patches", "regions"]
        missing = [k for k in required if k not in self.raw]
        if missing:
            raise ValueError(f"Configuration is missing sections: {missing}")
        for name, v in self.raw["patches"].items():
            if v is None or v.get("lat") is None or v.get("lon") is None:
                raise ValueError(f"Patch {name} has no centre coordinates")
        for name, v in self.raw["regions"].items():
            if len(v["lat"]) != 2 or len(v["lon"]) != 2:
                raise ValueError(f"Region {name} must have two latitude and two longitude bounds")


def standardize_grid(obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Rename coordinates to ``lat``/``lon``, put longitudes in [-180, 180)
    and sort both axes in increasing order."""
    rename = {}
    for old, new in (("latitude", "lat"), ("longitude", "lon")):
        if old in obj.dims or old in obj.coords:
            rename[old] = new
    if rename:
        obj = obj.rename(rename)
    lon = obj["lon"]
    if float(lon.max()) > 180.0:
        obj = obj.assign_coords(lon=(((lon + 180.0) % 360.0) - 180.0))
    return obj.sortby("lon").sortby("lat")


def lon_difference(a, b):
    """Signed longitude difference a - b wrapped to [-180, 180)."""
    return ((np.asarray(a) - np.asarray(b) + 180.0) % 360.0) - 180.0


def to_model_lon(lon: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    """Express longitudes in the convention of ``target`` (0-360 or -180-180)."""
    if float(target.max()) > 180.0:
        return lon % 360.0
    return ((lon + 180.0) % 360.0) - 180.0


def box_mask(lat: xr.DataArray, lon: xr.DataArray, box: Box) -> xr.DataArray:
    """Boolean mask of grid points inside ``box`` (handles the dateline and
    grids stored in 0-360 longitudes)."""
    lon180 = ((lon + 180.0) % 360.0) - 180.0
    west, east = box.lon
    if west <= east:
        in_lon = (lon180 >= west) & (lon180 <= east)
    else:  # box crosses the dateline
        in_lon = (lon180 >= west) | (lon180 <= east)
    in_lat = (lat >= box.lat[0]) & (lat <= box.lat[1])
    return in_lat & in_lon


def area_weights(lat: xr.DataArray) -> xr.DataArray:
    return np.cos(np.deg2rad(lat)).clip(min=0.0)


def weighted_mean(da: xr.DataArray, mask: xr.DataArray | None = None) -> xr.DataArray:
    """Area-weighted mean over lat/lon, optionally restricted to ``mask``.
    Missing values are ignored."""
    w = area_weights(da["lat"]) * xr.ones_like(da["lon"])
    if mask is not None:
        w = w.where(mask, 0.0)
    w = w.where(da.notnull(), 0.0)
    return (da.fillna(0.0) * w).sum(("lat", "lon")) / w.sum(("lat", "lon"))


def box_mean(da: xr.DataArray, box: Box) -> xr.DataArray:
    return weighted_mean(da, box_mask(da["lat"], da["lon"], box))


def great_circle_deg(lat0: float, lon0: float, lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """Great-circle distance in degrees from (lat0, lon0) to every grid point."""
    p0, l0 = np.deg2rad(lat0), np.deg2rad(lon0)
    p, lam = np.deg2rad(lat), np.deg2rad(lon)
    cosd = np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(lam - l0)
    return np.rad2deg(np.arccos(cosd.clip(-1.0, 1.0)))


def remote_mask(patch: Patch, lat: xr.DataArray, lon: xr.DataArray, distance_deg: float) -> xr.DataArray:
    """Grid points farther than ``distance_deg`` from the patch centre."""
    return great_circle_deg(patch.lat, patch.lon, lat, lon) > distance_deg


def patch_weight(patch: Patch, lat: xr.DataArray, lon: xr.DataArray, taper_deg: float = 0.0) -> xr.DataArray:
    """Perturbation shape in [0, 1]: 1 inside the patch, cosine-squared decay
    over ``taper_deg`` outside its edges (sharp box when taper is zero)."""
    dlat = np.abs(lat - patch.lat) - patch.lat_span / 2
    dlon = np.abs(xr.DataArray(lon_difference(lon, patch.lon), coords=lon.coords)) - patch.lon_span / 2
    if taper_deg <= 0:
        return ((dlat <= 0) & (dlon <= 0)).astype(float)

    def ramp(d):
        x = (d / taper_deg).clip(0.0, 1.0)
        return np.cos(0.5 * np.pi * x) ** 2

    return ramp(dlat) * ramp(dlon)


def benjamini_hochberg(p: np.ndarray, q: float = 0.10) -> np.ndarray:
    """Benjamini-Hochberg procedure. Returns a boolean array of rejections
    with the shape of ``p``; NaN p-values are never rejected."""
    p = np.asarray(p, dtype=float)
    flat = p.ravel()
    valid = np.isfinite(flat)
    out = np.zeros(flat.shape, dtype=bool)
    pv = flat[valid]
    n = pv.size
    if n == 0:
        return out.reshape(p.shape)
    order = np.argsort(pv)
    thresh = q * np.arange(1, n + 1) / n
    below = pv[order] <= thresh
    if below.any():
        kmax = np.max(np.nonzero(below)[0])
        reject = np.zeros(n, dtype=bool)
        reject[order[: kmax + 1]] = True
        out[np.nonzero(valid)[0]] = reject
    return out.reshape(p.shape)


def fdr_threshold(p: np.ndarray, q: float = 0.10) -> float:
    """Largest p-value rejected by Benjamini-Hochberg (``nan`` if none)."""
    p = np.asarray(p, dtype=float)
    rej = benjamini_hochberg(p, q)
    return float(np.nanmax(np.where(rej, p, np.nan))) if rej.any() else float("nan")


def mad_sd(x: np.ndarray, axis=None) -> np.ndarray:
    """Standard deviation estimated from the median absolute deviation."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def two_sided_p(t: np.ndarray, df: float) -> np.ndarray:
    return 2.0 * stats.t.sf(np.abs(t), df)


def one_sample_t(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Student t statistic of the mean against zero along ``axis``.
    Returns (t, p, degrees of freedom)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    mean = x.mean(axis=axis)
    sd = x.std(axis=axis, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / (sd / math.sqrt(n))
    return t, two_sided_p(t, n - 1), n - 1


def expected_false_positives(n_tests: int, threshold: float, df: float) -> float:
    """Number of tests expected to exceed |t| >= threshold under the null."""
    return n_tests * float(two_sided_p(np.array(threshold), df))


def disjoint_pair_sets(n_items: int, n_pairs: int, max_samples: int | None = None,
                       seed: int = 0) -> list[tuple[tuple[int, int], ...]]:
    """Unordered sets of ``n_pairs`` disjoint pairs drawn from ``n_items``.

    Pairs are oriented (i < j). All sets are enumerated when their number does
    not exceed ``max_samples``; otherwise a random subset is returned.
    With 8 items and 2 pairs there are 210 sets."""
    if 2 * n_pairs > n_items:
        raise ValueError(f"Cannot draw {n_pairs} disjoint pairs from {n_items} items")
    total = math.comb(n_items, 2 * n_pairs) * _n_perfect_matchings(2 * n_pairs)
    if max_samples is None or total <= max_samples:
        result = set()
        for subset in itertools.combinations(range(n_items), 2 * n_pairs):
            for matching in _perfect_matchings(list(subset)):
                result.add(tuple(sorted(matching)))
        return sorted(result)
    rng = np.random.default_rng(seed)
    result = set()
    while len(result) < max_samples:
        idx = rng.choice(n_items, size=2 * n_pairs, replace=False)
        pairs = tuple(sorted(tuple(sorted(idx[k: k + 2])) for k in range(0, 2 * n_pairs, 2)))
        result.add(pairs)
    return sorted(result)


def _n_perfect_matchings(n: int) -> int:
    return math.factorial(n) // (2 ** (n // 2) * math.factorial(n // 2))


def _perfect_matchings(items: list[int]):
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        pair = (first, items[k])
        rest = items[1:k] + items[k + 1:]
        for m in _perfect_matchings(rest):
            yield [pair] + m


def sst_perturbation(forcing: xr.Dataset, patch: Patch, amplitude: float, cfg: Config) -> xr.DataArray:
    """Time-invariant SST anomaly field (K) for one patch.

    The anomaly is applied to open ocean only: it is weighted by the ocean
    fraction and by the ice-free fraction of each cell."""
    p = cfg["perturbation"]
    lat, lon = forcing["lat"], forcing["lon"]
    shape = patch_weight(patch, lat, lon, float(p.get("taper_deg", 0.0)))
    ocean = forcing[p["ocean_fraction_variable"]]
    if "time" in ocean.dims:
        ocean = ocean.isel(time=0, drop=True)
    weight = shape * ocean.clip(0.0, 1.0)
    ice_name = p.get("sea_ice_fraction_variable")
    delta = amplitude * weight
    if ice_name and ice_name in forcing:
        delta = delta * (1.0 - forcing[ice_name].clip(0.0, 1.0))
    return delta


def write_perturbed_forcing(src: Path, dst: Path, patch: Patch, sign: int, cfg: Config) -> Path:
    """Write a copy of the forcing file with the patch SST anomaly added."""
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.nc")
    var = cfg["perturbation"]["sst_variable"]
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    delta = sst_perturbation(ds, patch, sign * cfg.amplitude, cfg)
    attrs = ds[var].attrs
    ds[var] = (ds[var] + delta.transpose(*[d for d in ds[var].dims if d in delta.dims])).astype(ds[var].dtype)
    ds[var].attrs = attrs
    ds.attrs["sst_perturbation"] = (
        f"patch={patch.name} centre=({patch.lat},{patch.lon}) "
        f"span=({patch.lat_span},{patch.lon_span}) amplitude={sign * cfg.amplitude} K"
    )
    ds.to_netcdf(tmp)
    tmp.replace(dst)
    return dst


def write_member_initial_condition(src: Path, dst: Path, member: int, cfg: Config) -> Path:
    """Copy of the initial condition with a member-specific perturbation of
    amplitude ``ensemble.amplitude_k`` on the latitude circle closest to
    ``ensemble.latitude``. Member 0 is the unperturbed initial condition."""
    if member == 0:
        return src
    if dst.exists():
        return dst
    e = cfg["ensemble"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.nc")
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    da = ds[e["variable"]]
    ilat = int(np.abs(ds["lat"].values - float(e["latitude"])).argmin())
    rng = np.random.default_rng(1000 + member)
    noise = rng.standard_normal(ds.sizes["lon"]) * float(e["amplitude_k"])
    values = da.values.copy()
    lat_axis = da.dims.index("lat")
    lon_axis = da.dims.index("lon")
    index = [slice(None)] * da.ndim
    index[lat_axis] = ilat
    shape = [1] * da.ndim
    shape[lon_axis] = noise.size
    shape.pop(lat_axis)
    values[tuple(index)] += noise.reshape(shape)
    ds[e["variable"]] = (da.dims, values.astype(da.dtype), da.attrs)
    ds.attrs["ensemble_member"] = member
    ds.to_netcdf(tmp)
    tmp.replace(dst)
    return dst


log = logging.getLogger(__name__)

DONE = "DONE"
LOG_FILE = "inference.log"
MONTHLY_FILE = "monthly_mean_predictions.nc"
SIX_HOURLY_FILE = "autoregressive_predictions.nc"
DAILY_FILE = "daily_means.nc"


@dataclass(frozen=True)
class RunSpec:
    experiment: str          # "atlas" or "propagation"
    patch: Patch | None      # None for control runs
    sign: int                # +1, -1, or 0 for control runs
    member: int
    n_steps: int
    daily_output: bool = False

    @property
    def run_id(self) -> str:
        if self.patch is None:
            return f"control_m{self.member:02d}"
        return f"{self.patch.name}_{'plus' if self.sign > 0 else 'minus'}_m{self.member:02d}"


def run_dir(cfg: Config, experiment: str, run_id: str) -> Path:
    return cfg.path("runs_dir") / experiment / run_id


def is_done(cfg: Config, experiment: str, run_id: str) -> bool:
    return (run_dir(cfg, experiment, run_id) / DONE).exists()


def plan_atlas(cfg: Config, patches: list[Patch], n_members: int, with_controls: bool = True) -> list[RunSpec]:
    steps = int(cfg["atlas"]["n_years"]) * 365 * 24 // int(cfg["ace2"]["timestep_hours"])
    specs: list[RunSpec] = []
    if with_controls:
        specs += [RunSpec("atlas", None, 0, c, steps) for c in range(int(cfg["ensemble"]["n_controls"]))]
    for m in range(n_members):
        for patch in patches:
            for sign in (+1, -1):
                specs.append(RunSpec("atlas", patch, sign, m, steps))
    return specs


def plan_propagation(cfg: Config, patches: list[Patch], n_members: int) -> list[RunSpec]:
    p = cfg["propagation"]
    steps = int(p["n_days"]) * 24 // int(cfg["ace2"]["timestep_hours"])
    return [RunSpec("propagation", patch, sign, m, steps, daily_output=True)
            for patch in patches for m in range(n_members) for sign in (+1, -1)]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def check_storage(cfg: Config) -> None:
    s = cfg["storage"]
    for p in s["check_paths"]:
        path = Path(p).expanduser()
        if path.exists() and free_gb(path) < float(s["min_free_gb"]):
            raise RuntimeError(
                f"Only {free_gb(path):.1f} GB free on {path} "
                f"(minimum {s['min_free_gb']} GB). Free space and resume.")


def clean_run_dir(directory: Path, keep: list[str]) -> float:
    """Delete everything except the files listed in ``keep``. Returns GB freed."""
    freed = 0.0
    for item in directory.iterdir():
        if item.name in keep:
            continue
        if item.is_dir():
            freed += sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
            shutil.rmtree(item)
        else:
            freed += item.stat().st_size
            item.unlink()
    return freed / 1e9


def _set_data_path(node, directory: Path, filename: str) -> int:
    """Point every forcing dataset entry to ``directory/filename``."""
    count = 0
    if isinstance(node, dict):
        if "data_path" in node:
            node["data_path"] = str(directory)
            if "file_pattern" in node:
                node["file_pattern"] = filename
            count += 1
        for v in node.values():
            count += _set_data_path(v, directory, filename)
    elif isinstance(node, list):
        for v in node:
            count += _set_data_path(v, directory, filename)
    return count


def build_inference_config(cfg: Config, spec: RunSpec, out_dir: Path,
                           initial_condition: Path, forcing_file: Path) -> dict:
    a = cfg["ace2"]
    with open(cfg.ace2_dir / a["template_config"], encoding="utf-8") as f:
        conf = copy.deepcopy(yaml.safe_load(f))
    conf["experiment_dir"] = str(out_dir)
    conf["n_forward_steps"] = int(spec.n_steps)
    conf["checkpoint_path"] = str(cfg.ace2_dir / a["checkpoint_file"])
    ic = conf.setdefault("initial_condition", {})
    ic["path"] = str(initial_condition)
    if "start_indices" in ic:
        ic["start_indices"] = {"times": [a["start_time"]]}
    n = _set_data_path(conf.setdefault("forcing_loader", {}), forcing_file.parent, forcing_file.name)
    if n == 0:
        raise ValueError("No 'data_path' entry found under forcing_loader in the template config")
    if n > 1:
        log.warning("Template has %d forcing datasets; all were redirected to %s", n, forcing_file)
    writer = conf.setdefault("data_writer", {})
    writer["save_monthly_files"] = True
    writer["save_prediction_files"] = bool(spec.daily_output)
    writer["names"] = cfg.variables
    conf.setdefault("logging", {}).update({"log_to_wandb": False, "log_to_screen": True})
    return conf


def prepare_inputs(cfg: Config, spec: RunSpec) -> tuple[Path, Path]:
    a, cache = cfg["ace2"], cfg.path("cache_dir")
    ic_src = cfg.ace2_dir / a["initial_condition"]
    forcing_src = cfg.ace2_dir / a["forcing_file"]
    ic = write_member_initial_condition(
        ic_src, cache / "initial_conditions" / f"ic_m{spec.member:02d}.nc", spec.member, cfg)
    if spec.patch is None:
        return ic, forcing_src
    tag = f"{spec.patch.name}_{'plus' if spec.sign > 0 else 'minus'}"
    forcing = write_perturbed_forcing(
        forcing_src, cache / "forcing" / tag / forcing_src.name, spec.patch, spec.sign, cfg)
    return ic, forcing


def release_forcing_cache(cfg: Config, specs: list[RunSpec], patch: Patch) -> None:
    """Delete the perturbed forcing of a patch once all its runs are done."""
    if not cfg["storage"].get("delete_forcing_cache_after_patch", True):
        return
    if all(is_done(cfg, s.experiment, s.run_id) for s in specs if s.patch == patch):
        for sign in ("plus", "minus"):
            shutil.rmtree(cfg.path("cache_dir") / "forcing" / f"{patch.name}_{sign}", ignore_errors=True)


def six_hourly_to_daily(src: Path, dst: Path, variables: list[str], steps_per_day: int) -> None:
    with xr.open_dataset(src) as ds:
        ds = ds[[v for v in variables if v in ds]]
        if "sample" in ds.dims:
            ds = ds.isel(sample=0, drop=True)
        n_days = ds.sizes["time"] // steps_per_day
        ds = ds.isel(time=slice(0, n_days * steps_per_day))
        day = xr.DataArray([i // steps_per_day for i in range(ds.sizes["time"])], dims="time")
        daily = ds.drop_vars([c for c in ds.coords if c not in ("lat", "lon")], errors="ignore")
        daily = daily.groupby(day.rename("day")).mean("time")
        daily = daily.assign_coords(day=daily["day"] + 1)
        daily.load().to_netcdf(dst)


def execute(cfg: Config, spec: RunSpec, retries: int = 1) -> Path:
    out = run_dir(cfg, spec.experiment, spec.run_id)
    if (out / DONE).exists():
        return out
    check_storage(cfg)
    ic, forcing = prepare_inputs(cfg, spec)
    for attempt in range(retries + 1):
        if out.exists():
            failed = out.parent / "_incomplete" / f"{spec.run_id}_attempt{attempt}"
            failed.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(failed, ignore_errors=True)
            shutil.move(str(out), str(failed))
        out.mkdir(parents=True)
        conf_path = out / "inference_config.yaml"
        with open(conf_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(build_inference_config(cfg, spec, out, ic, forcing), f, sort_keys=False)
        cmd = list(cfg["ace2"]["command"]) + [str(conf_path)]
        log.info("Running %s (attempt %d)", spec.run_id, attempt + 1)
        with open(out / LOG_FILE, "w", encoding="utf-8") as logf:
            code = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT)
        if code == 0 and (out / MONTHLY_FILE).exists():
            break
        log.error("Run %s failed with exit code %s; see %s", spec.run_id, code, out / LOG_FILE)
    else:
        raise RuntimeError(f"Run {spec.run_id} failed after {retries + 1} attempts")
    if spec.daily_output:
        steps_per_day = 24 // int(cfg["ace2"]["timestep_hours"])
        six_hourly_to_daily(out / SIX_HOURLY_FILE, out / DAILY_FILE, cfg.variables, steps_per_day)
    (out / DONE).touch()
    freed = clean_run_dir(out, list(cfg["storage"]["keep_files"]))
    log.info("Finished %s (%.2f GB of intermediate files removed)", spec.run_id, freed)
    return out


def execute_all(cfg: Config, specs: list[RunSpec]) -> None:
    pending = [s for s in specs if not is_done(cfg, s.experiment, s.run_id)]
    log.info("%d runs planned, %d already complete, %d to run",
             len(specs), len(specs) - len(pending), len(pending))
    for i, spec in enumerate(pending, 1):
        log.info("[%d/%d] %s", i, len(pending), spec.run_id)
        execute(cfg, spec)
        if spec.patch is not None:
            release_forcing_cache(cfg, specs, spec.patch)


log = logging.getLogger(__name__)

SECONDS_PER_DAY = 86400.0


def to_physical_units(ds: xr.Dataset) -> xr.Dataset:
    """Precipitation rate from kg m-2 s-1 to mm day-1; other fields unchanged."""
    if "PRATEsfc" in ds:
        units = ds["PRATEsfc"].attrs.get("units", "kg/m**2/s")
        if "day" not in units:
            ds["PRATEsfc"] = ds["PRATEsfc"] * SECONDS_PER_DAY
            ds["PRATEsfc"].attrs["units"] = "mm/day"
    return ds


def _month_numbers(ds: xr.Dataset) -> np.ndarray:
    for name in ("time", "valid_time"):
        if name in ds.coords or name in ds:
            try:
                return ds[name].dt.month.values
            except (AttributeError, TypeError):
                pass
    log.warning("No usable time coordinate; months are assumed to start in January")
    return (np.arange(ds.sizes["time"]) % 12) + 1


def open_monthly(path: Path, variables: list[str]) -> xr.Dataset:
    try:
        decode = xr.coders.CFDatetimeCoder(use_cftime=True)
        opened = xr.open_dataset(path, decode_times=decode)
    except AttributeError:  # older xarray
        opened = xr.open_dataset(path, use_cftime=True)
    with opened as ds:
        months = _month_numbers(ds)
        ds = ds[[v for v in variables if v in ds]]
        if "sample" in ds.dims:
            ds = ds.isel(sample=0, drop=True)
        ds = ds.load()
    ds = ds.drop_vars([c for c in ds.coords if c not in ("lat", "lon")], errors="ignore")
    ds = ds.assign_coords(month=("time", months))
    return to_physical_units(standardize_grid(ds))


def seasonal_means(ds: xr.Dataset, seasons: dict[str, list[int]]) -> xr.Dataset:
    out = []
    for name, months in seasons.items():
        sel = ds.where(ds["month"].isin(months), drop=True)
        out.append(sel.mean("time").expand_dims(season=[name]))
    return xr.concat(out, "season").drop_vars("month", errors="ignore")


def seasonal_fields(cfg: Config, experiment: str, run_id: str) -> xr.Dataset:
    """Seasonal means of one run, cached in ``results_dir/seasonal``."""
    cache = cfg.path("results_dir") / "seasonal" / experiment / f"{run_id}.nc"
    if cache.exists():
        return xr.open_dataset(cache).load()
    ds = open_monthly(run_dir(cfg, experiment, run_id) / MONTHLY_FILE, cfg.variables)
    seas = seasonal_means(ds, cfg.seasons)
    cache.parent.mkdir(parents=True, exist_ok=True)
    seas.to_netcdf(cache)
    return seas


def load_controls(cfg: Config, experiment: str = "atlas") -> xr.Dataset:
    ids = [f"control_m{c:02d}" for c in range(int(cfg["ensemble"]["n_controls"]))]
    ids = [i for i in ids if is_done(cfg, experiment, i)]
    if len(ids) < 2:
        raise RuntimeError(f"At least two completed control runs are needed, found {len(ids)}")
    return xr.concat([seasonal_fields(cfg, experiment, i) for i in ids], "control")


def available_members(cfg: Config, experiment: str, patch: Patch, max_members: int = 99) -> list[int]:
    members = []
    for m in range(max_members):
        plus, minus = f"{patch.name}_plus_m{m:02d}", f"{patch.name}_minus_m{m:02d}"
        if is_done(cfg, experiment, plus) and is_done(cfg, experiment, minus):
            members.append(m)
    return members


def load_responses(cfg: Config, patches: list[Patch], experiment: str = "atlas",
                   min_members: int = 1) -> xr.Dataset:
    """Paired responses R = (X(+A) - X(-A)) / (2A), per kelvin of SST anomaly,
    with dimensions (patch, member, season, lat, lon)."""
    per_patch = []
    for patch in patches:
        members = available_members(cfg, experiment, patch)
        if len(members) < min_members:
            log.warning("Patch %s skipped: %d complete members", patch.name, len(members))
            continue
        resp = []
        for m in members:
            plus = seasonal_fields(cfg, experiment, f"{patch.name}_plus_m{m:02d}")
            minus = seasonal_fields(cfg, experiment, f"{patch.name}_minus_m{m:02d}")
            resp.append(((plus - minus) / (2 * cfg.amplitude)).expand_dims(member=[m]))
        per_patch.append(xr.concat(resp, "member").expand_dims(patch=[patch.name]))
    if not per_patch:
        raise RuntimeError("No patch has complete paired runs")
    return xr.concat(per_patch, "patch")


def load_daily_responses(cfg: Config, patch: Patch) -> xr.Dataset:
    """Daily paired responses (member, day, lat, lon) of a propagation run."""
    resp = []
    for m in available_members(cfg, "propagation", patch):
        plus = xr.open_dataset(run_dir(cfg, "propagation", f"{patch.name}_plus_m{m:02d}") / DAILY_FILE)
        minus = xr.open_dataset(run_dir(cfg, "propagation", f"{patch.name}_minus_m{m:02d}") / DAILY_FILE)
        diff = to_physical_units(standardize_grid((plus - minus).load())) / (2 * cfg.amplitude)
        resp.append(diff.expand_dims(member=[m]))
    if not resp:
        raise RuntimeError(f"No complete propagation members for {patch.name}")
    return xr.concat(resp, "member")


def control_pair_responses(controls: xr.Dataset, amplitude: float) -> xr.Dataset:
    """Pseudo-responses (C_i - C_j) / (2A) for all control pairs i < j."""
    n = controls.sizes["control"]
    diffs = [((controls.isel(control=i) - controls.isel(control=j)) / (2 * amplitude))
             .expand_dims(pair=[f"{i}-{j}"]) for i, j in itertools.combinations(range(n), 2)]
    return xr.concat(diffs, "pair")


def box_responses(cfg: Config, responses: xr.Dataset, controls: xr.Dataset) -> pd.DataFrame:
    a = cfg["atlas"]
    amp = cfg.amplitude
    climatology = controls.mean("control")
    df = controls.sizes["control"] - 1
    rows = []
    for var in responses.data_vars:
        for region in cfg.regions.values():
            r_box = box_mean(responses[var], region)            # patch, member, season
            c_box = box_mean(controls[var], region)             # control, season
            clim = box_mean(climatology[var], region)           # season
            for season in responses["season"].values:
                rs = r_box.sel(season=season)
                sd_controls = np.sqrt(2.0) * float(c_box.sel(season=season).std("control", ddof=1)) / (2 * amp)
                sd_patches = float(mad_sd(rs.mean("member").values)) * np.sqrt(rs.sizes["member"])
                sd = max(sd_controls, sd_patches)
                dry = var == "PRATEsfc" and float(clim.sel(season=season)) < float(a["dry_season_mm_day"])
                for patch in rs["patch"].values:
                    vals = rs.sel(patch=patch).dropna("member").values
                    m = vals.size
                    mean = float(vals.mean())
                    t = mean / (sd / np.sqrt(m)) if sd > 0 else np.nan
                    rows.append(dict(
                        variable=var, region=region.name, season=str(season), patch=str(patch),
                        response_per_k=mean, n_members=m, noise_sd=sd, t=t,
                        p=float(two_sided_p(np.array(t), df)), df=df,
                        members_agree=bool(np.all(np.sign(vals) == np.sign(mean))),
                        dry_season=dry))
    table = pd.DataFrame(rows)
    tested = ~table["dry_season"]
    table["fdr_significant"] = False
    table.loc[tested, "fdr_significant"] = benjamini_hochberg(table.loc[tested, "p"].values, float(a["fdr_q"]))
    table["retained"] = table["fdr_significant"] & table["members_agree"]
    table.attrs["n_tests"] = int(tested.sum())
    table.attrs["expected_by_chance"] = expected_false_positives(
        int(tested.sum()), float(a["t_threshold"]), float(table["df"].iloc[0]))
    return table


def remote_statistic(field: xr.DataArray, mask: xr.DataArray) -> xr.DataArray:
    return weighted_mean(field ** 2, mask)


def field_significance(cfg: Config, responses: xr.Dataset, controls: xr.Dataset,
                       patches: dict[str, Patch]) -> pd.DataFrame:
    a = cfg["atlas"]
    amp = cfg.amplitude
    n_ctrl = controls.sizes["control"]
    rows = []
    for name in responses["patch"].values:
        patch = patches[str(name)]
        r = responses.sel(patch=name).dropna("member", how="all")
        m = r.sizes["member"]
        pair_sets = disjoint_pair_sets(n_ctrl, m, int(a["max_null_samples"]))
        mask = remote_mask(patch, r["lat"], r["lon"], float(a["remote_distance_deg"]))
        for var in r.data_vars:
            s_obs = remote_statistic(r[var].mean("member"), mask)       # season
            null = []
            for pairs in pair_sets:
                pseudo = sum((controls[var].isel(control=i) - controls[var].isel(control=j))
                             for i, j in pairs) / (m * 2 * amp)
                null.append(remote_statistic(pseudo, mask))
            null = xr.concat(null, "sample")
            for season in r["season"].values:
                obs = float(s_obs.sel(season=season))
                nv = null.sel(season=season).values
                rows.append(dict(
                    patch=str(name), variable=var, season=str(season), statistic=obs,
                    null_median=float(np.median(nv)), intensity=obs / float(np.median(nv)),
                    p=(1 + np.sum(nv >= obs)) / (1 + nv.size), n_null=nv.size, n_members=m))
    table = pd.DataFrame(rows)
    table["p_min"] = 1.0 / (1 + table["n_null"])
    table["fdr_significant"] = benjamini_hochberg(table["p"].values, float(a["fdr_q"]))
    return table


def noise_ratio(responses: xr.Dataset, controls: xr.Dataset, amplitude: float) -> pd.DataFrame:
    """Ratio of the spread of patch responses to that of control pairs, per
    variable and season. Values well above 1 flag seasons where the paired
    design does not remove internal variability as expected."""
    noise = control_pair_responses(controls, amplitude)
    rows = []
    for var in responses.data_vars:
        for season in responses["season"].values:
            rp = responses[var].sel(season=season)
            rc = noise[var].sel(season=season)
            sp = float(np.sqrt(weighted_mean(rp.var("member", ddof=1)).mean()))
            sc = float(np.sqrt(weighted_mean(rc.var("pair", ddof=1))))
            rows.append(dict(variable=var, season=str(season), ratio=sp / sc if sc else np.nan))
    return pd.DataFrame(rows)


def gridpoint_fdr(cfg: Config, responses: xr.Dataset, patches: dict[str, Patch]) -> tuple[pd.DataFrame, xr.Dataset]:
    """Member t-tests at each grid point, Benjamini-Hochberg over the remote
    domain. Returns the summary table and the significance masks."""
    a = cfg["atlas"]
    q = float(a["fdr_q"])
    rows, masks = [], {}
    for name in responses["patch"].values:
        patch = patches[str(name)]
        r = responses.sel(patch=name).dropna("member", how="all")
        remote = remote_mask(patch, r["lat"], r["lon"], float(a["remote_distance_deg"]))
        w = (area_weights(r["lat"]) * xr.ones_like(r["lon"])).where(remote, 0.0)
        for var in r.data_vars:
            sig_season = []
            for season in r["season"].values:
                x = r[var].sel(season=season).transpose("member", "lat", "lon").values
                t, p, df = one_sample_t(x, axis=0)
                p_remote = np.where(remote.transpose("lat", "lon").values, p, np.nan)
                sig = benjamini_hochberg(p_remote, q)
                sig_da = xr.DataArray(sig, coords={"lat": r["lat"], "lon": r["lon"]}, dims=("lat", "lon"))
                frac = float((w * sig_da).sum() / w.sum())
                rows.append(dict(patch=str(name), variable=var, season=str(season),
                                 n_members=x.shape[0], df=df,
                                 remote_area_significant_pct=100 * frac))
                sig_season.append(sig_da.expand_dims(season=[season]))
            masks[f"{name}_{var}"] = xr.concat(sig_season, "season")
    return pd.DataFrame(rows), xr.Dataset(masks)


def remove_band_mean(field: xr.DataArray, band: tuple[float, float]) -> xr.DataArray:
    """Subtract the daily area mean over a latitude band. This removes any
    spatially uniform offset (for example from global mass constraints) so
    that only the redistribution of the field is analysed."""
    band_box = Box("band", band, (-180.0, 180.0))
    return field - weighted_mean(field, box_mask(field["lat"], field["lon"], band_box))


def hovmoller(field: xr.DataArray, band: tuple[float, float]) -> xr.DataArray:
    """Latitude-weighted mean over a band, giving (..., day, lon)."""
    sel = field.sel(lat=slice(band[0], band[1]))
    w = np.cos(np.deg2rad(sel["lat"]))
    return sel.weighted(w).mean("lat")


def member_decorrelation_day(field: xr.DataArray, band: tuple[float, float], threshold: float) -> int | None:
    """First day on which the mean pattern correlation between ensemble
    members (over the band) drops below ``threshold``. Before this day the
    members are not yet independent and their spread underestimates noise."""
    sel = field.sel(lat=slice(band[0], band[1]))
    members = sel["member"].values
    if members.size < 2:
        return None
    for day in sel["day"].values:
        x = sel.sel(day=day)
        cors = []
        for a, b in itertools.combinations(members, 2):
            u = x.sel(member=a).values.ravel()
            v = x.sel(member=b).values.ravel()
            if np.std(u) > 0 and np.std(v) > 0:
                cors.append(np.corrcoef(u, v)[0, 1])
        if cors and np.mean(cors) < threshold:
            return int(day)
    return None


def regional_timeseries(cfg: Config, field: xr.DataArray, regions: list[str]) -> xr.Dataset:
    boxes = cfg.regions
    return xr.Dataset({r: box_mean(field, boxes[r]) for r in regions})


def arrival_table(cfg: Config, series: xr.Dataset) -> pd.DataFrame:
    """Final response (mean over the final window), its t statistic across
    members, and the first day on which the smoothed ensemble mean reaches a
    given fraction of the final value with the same sign."""
    p = cfg["propagation"]
    d0, d1 = p["final_window_days"]
    frac = float(p["arrival_fraction"])
    smooth = int(p["smoothing_days"])
    rows = []
    for region in series.data_vars:
        s = series[region]
        final_members = s.sel(day=slice(d0, d1)).mean("day")
        t, pval, df = one_sample_t(final_members.values)
        final = float(final_members.mean())
        mean_series = s.mean("member").rolling(day=smooth, center=True, min_periods=1).mean()
        reached = mean_series.where(np.sign(mean_series) == np.sign(final))
        reached = reached.where(np.abs(reached) >= frac * abs(final), drop=True)
        rows.append(dict(region=region, final_response_per_k=final, t=float(t), p=float(pval), df=df,
                         arrival_day=int(reached["day"][0]) if reached.size else None))
    return pd.DataFrame(rows)


def open_monthly_field(path: Path, candidates: list[str]) -> xr.DataArray:
    ds = xr.open_dataset(path)
    if "valid_time" in ds.dims and "time" not in ds.dims:
        ds = ds.rename(valid_time="time")
    name = next((c for c in candidates if c in ds), None)
    if name is None:
        raise KeyError(f"None of {candidates} found in {path}")
    da = ds[name]
    for extra in ("expver", "number", "level"):
        if extra in da.dims:
            da = da.isel({extra: 0}, drop=True)
    return standardize_grid(da)


def seasonal_series(da: xr.DataArray, months: list[int], years: tuple[int, int]) -> xr.DataArray:
    """One value per year: mean over the given months of that year."""
    da = da.sel(time=slice(f"{years[0]}-01-01", f"{years[1]}-12-31"))
    da = da.where(da["time"].dt.month.isin(months), drop=True)
    return da.groupby("time.year").mean("time")


def detrend(da: xr.DataArray, dim: str = "year") -> xr.DataArray:
    fit = da.polyfit(dim, 1, skipna=True)
    return da - xr.polyval(da[dim], fit["polyfit_coefficients"])


def area_index(sst: xr.DataArray, box: Box) -> xr.DataArray:
    return box_mean(sst, box)


def regression_maps(field: xr.DataArray, index: xr.DataArray,
                    control: xr.DataArray | None = None) -> xr.Dataset:
    """Least-squares slope of ``field`` on ``index`` (per unit of index), with
    an optional second predictor ``control`` held fixed (partial regression).
    All series are standardised to zero mean; returns slope, t and p."""
    y = field - field.mean("year")
    preds = [index - index.mean("year")]
    if control is not None:
        preds.append(control - control.mean("year"))
    X = np.column_stack([p.values for p in preds])
    n, k = X.shape
    Y = y.transpose("year", ...).values.reshape(n, -1)
    valid = np.all(np.isfinite(Y), axis=0)
    beta = np.full((k, Y.shape[1]), np.nan)
    resid_var = np.full(Y.shape[1], np.nan)
    b, res, _, _ = np.linalg.lstsq(X, Y[:, valid], rcond=None)
    beta[:, valid] = b
    resid = Y[:, valid] - X @ b
    resid_var[valid] = (resid ** 2).sum(0) / (n - k - 1)
    cov = np.linalg.inv(X.T @ X)
    se = np.sqrt(resid_var * cov[0, 0])
    t = beta[0] / se
    p = 2 * stats.t.sf(np.abs(t), n - k - 1)
    shape = y.isel(year=0).shape
    coords = {c: y.coords[c] for c in ("lat", "lon")}
    mk = lambda a: xr.DataArray(a.reshape(shape), coords=coords, dims=("lat", "lon"))
    return xr.Dataset({"slope": mk(beta[0]), "t": mk(t), "p": mk(p)})


def add_fdr(ds: xr.Dataset, q: float) -> xr.Dataset:
    ds["fdr_significant"] = (("lat", "lon"), benjamini_hochberg(ds["p"].values, q))
    return ds


def pattern_correlation(a: xr.DataArray, b: xr.DataArray, domain: Box) -> float:
    """Centred, area-weighted pattern correlation of two fields over a domain."""
    b = b.interp(lat=a["lat"], lon=a["lon"])
    mask = box_mask(a["lat"], a["lon"], domain) & a.notnull() & b.notnull()
    am = a - weighted_mean(a, mask)
    bm = b - weighted_mean(b, mask)
    cov = weighted_mean(am * bm, mask)
    return float(cov / np.sqrt(weighted_mean(am ** 2, mask) * weighted_mean(bm ** 2, mask)))


def observed_green_function(cfg: Config, patch: Patch, season_months: list[int],
                            field: xr.DataArray, sst: xr.DataArray) -> dict[str, xr.Dataset]:
    """Regression of a seasonal field on the patch SST index, raw and with
    the Nino 3.4 index of the same season as a second predictor."""
    o = cfg["observations"]
    years = tuple(o["period"])
    nino_box = Box("nino34", tuple(o["nino34"]["lat"]), tuple(o["nino34"]["lon"]))
    sst_s = detrend(seasonal_series(sst, season_months, years))
    idx = area_index(sst_s, patch.box)
    nino = area_index(sst_s, nino_box)
    fld = detrend(seasonal_series(field, season_months, years))
    idx, nino, fld = xr.align(idx, nino, fld, join="inner")
    q = float(cfg["atlas"]["fdr_q"])
    out = {
        "raw": add_fdr(regression_maps(fld, idx), q),
        "enso_removed": add_fdr(regression_maps(fld, idx, nino), q),
    }
    out["raw"].attrs["index_nino34_correlation"] = float(np.corrcoef(idx.values, nino.values)[0, 1])
    out["raw"].attrs["n_years"] = int(idx.sizes["year"])
    return out


def compare_regions(cfg: Config, model: xr.DataArray, observed: dict[str, xr.Dataset],
                    regions: list[str]) -> pd.DataFrame:
    boxes = cfg.regions
    rows = []
    for r in regions:
        rows.append(dict(region=r,
                         observed=float(box_mean(observed["raw"]["slope"], boxes[r])),
                         observed_enso_removed=float(box_mean(observed["enso_removed"]["slope"], boxes[r])),
                         model=float(box_mean(model, boxes[r]))))
    return pd.DataFrame(rows)


try:
    import cartopy.crs as ccrs
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})


def _letter(ax, i: int) -> None:
    ax.text(0.0, 1.02, string.ascii_lowercase[i], transform=ax.transAxes,
            fontweight="bold", va="bottom", ha="left")


def _symmetric_levels(field: np.ndarray, n: int = 21) -> np.ndarray:
    vmax = np.nanpercentile(np.abs(field), 98) or 1.0
    return np.linspace(-vmax, vmax, n)


def _map_axes(fig, nrows, ncols, i):
    if HAS_CARTOPY:
        ax = fig.add_subplot(nrows, ncols, i + 1, projection=ccrs.PlateCarree())
        ax.coastlines(linewidth=0.4)
        return ax, {"transform": ccrs.PlateCarree()}
    ax = fig.add_subplot(nrows, ncols, i + 1)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    return ax, {}


def response_maps(fields: dict[str, xr.DataArray], masks: dict[str, xr.DataArray | None],
                  units: str, out: Path, ncols: int = 2, boxes=None) -> None:
    """One panel per entry of ``fields``; significant points are stippled."""
    n = len(fields)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 2.4 * nrows))
    levels = _symmetric_levels(np.concatenate([f.values.ravel() for f in fields.values()]))
    for i, (title, f) in enumerate(fields.items()):
        ax, kw = _map_axes(fig, nrows, ncols, i)
        cf = ax.contourf(f["lon"], f["lat"], f.transpose("lat", "lon"), levels=levels,
                         cmap="RdBu_r", extend="both", **kw)
        m = masks.get(title)
        if m is not None and bool(m.any()):
            yy, xx = np.nonzero(m.transpose("lat", "lon").values)
            ax.scatter(f["lon"].values[xx][::2], f["lat"].values[yy][::2], s=0.3, c="k", **kw)
        for b in (boxes or {}).get(title, []):
            ax.plot([b.lon[0], b.lon[1], b.lon[1], b.lon[0], b.lon[0]],
                    [b.lat[0], b.lat[0], b.lat[1], b.lat[1], b.lat[0]], "k-", lw=0.8, **kw)
        ax.set_title(title)
        _letter(ax, i)
    cax = fig.add_axes([0.25, -0.02, 0.5, 0.02])
    fig.colorbar(cf, cax=cax, orientation="horizontal", label=units)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def box_matrix(table: pd.DataFrame, variable: str, out: Path, seasons: list[str]) -> None:
    """t statistics of regional responses, patches by regions, one panel per
    season. Retained links (FDR and member agreement) are framed."""
    sub = table[table["variable"] == variable]
    fig, axes = plt.subplots(1, len(seasons), figsize=(3.2 * len(seasons), 4.2), sharey=True)
    for i, (ax, season) in enumerate(zip(np.atleast_1d(axes), seasons)):
        s = sub[sub["season"] == season]
        t = s.pivot(index="patch", columns="region", values="t")
        keep = s.pivot(index="patch", columns="region", values="retained").reindex_like(t)
        dry = s.pivot(index="patch", columns="region", values="dry_season").reindex_like(t)
        im = ax.imshow(t.where(~dry.astype(bool)).values, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
        for (r, c), flag in np.ndenumerate(keep.fillna(False).values.astype(bool)):
            if flag:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, lw=1.5))
        ax.set_xticks(range(t.shape[1]), t.columns, rotation=90)
        ax.set_yticks(range(t.shape[0]), t.index)
        ax.set_title(season)
        _letter(ax, i)
    fig.colorbar(im, ax=axes, shrink=0.7, label="t statistic")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def hovmoller_plot(hov: xr.DataArray, units: str, out: Path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    levels = _symmetric_levels(hov.values)
    cf = ax.contourf(hov["lon"], hov["day"], hov.transpose("day", "lon"), levels=levels,
                     cmap="RdBu_r", extend="both")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Day after onset")
    ax.set_title(title)
    fig.colorbar(cf, ax=ax, label=units)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def regional_series_plot(series: xr.Dataset, units: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name in series.data_vars:
        s = series[name]
        line, = ax.plot(s["day"], s.mean("member"), label=name.replace("_", " "))
        ax.fill_between(s["day"], s.min("member"), s.max("member"), color=line.get_color(), alpha=0.15)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Day after onset")
    ax.set_ylabel(units)
    ax.legend(frameon=False, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


UNITS = {"PRATEsfc": "mm day$^{-1}$ K$^{-1}$", "TMP2m": "K K$^{-1}$", "PRESsfc": "Pa K$^{-1}$",
         "h500": "m K$^{-1}$", "UGRD10m": "m s$^{-1}$ K$^{-1}$", "VGRD10m": "m s$^{-1}$ K$^{-1}$"}

NOAA_URLS = {
    "sst_file": "https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v5/sst.mnmean.nc",
    "precip_file": "https://downloads.psl.noaa.gov/Datasets/gpcp/precip.mon.mean.nc",
    "pressure_control_file": "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.derived/surface/slp.mon.mean.nc",
}

OBS_FIELDS = {
    "pressure": ("pressure_file", ["sp", "surface_pressure"], "PRESsfc", 1.0, "Pa K$^{-1}$"),
    "pressure_control": ("pressure_control_file", ["slp"], "PRESsfc", 100.0, "Pa K$^{-1}$"),
    "precip": ("precip_file", ["precip"], "PRATEsfc", 1.0, "mm day$^{-1}$ K$^{-1}$"),
}


def load_config(path: str | None) -> Config:
    if path:
        return Config.load(path)
    return Config(yaml.safe_load(DEFAULT_CONFIG))


def setup_logging(cfg: Config, name: str, verbose: bool) -> None:
    log_dir = cfg.path("results_dir") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / f"{name}.log")])


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def cmd_write_config(cfg: Config, args) -> None:
    Path(args.output).write_text(DEFAULT_CONFIG.lstrip(), encoding="utf-8")
    print("Configuration written to", args.output)


def cmd_check(cfg: Config, args) -> None:
    """Short unperturbed run confirming that ACE2 produces the expected variables."""
    steps = args.days * 24 // int(cfg["ace2"]["timestep_hours"])
    out = execute(cfg, RunSpec("check", None, 0, 0, steps))
    with xr.open_dataset(out / MONTHLY_FILE) as ds:
        missing = [v for v in cfg.variables if v not in ds]
    if missing:
        raise SystemExit(f"Missing output variables: {missing}")
    print("ACE2 inference is working.")


def cmd_atlas(cfg: Config, args) -> None:
    """Control runs and paired patch runs; completed runs are skipped."""
    members = args.members or int(cfg["atlas"]["n_members"])
    specs = plan_atlas(cfg, cfg.select_patches(args.patches), members, not args.no_controls)
    if args.dry_run:
        print("\n".join(s.run_id for s in specs))
        return
    execute_all(cfg, specs)


def cmd_box_responses(cfg: Config, args) -> None:
    out = cfg.path("results_dir") / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    controls = load_controls(cfg)
    responses = load_responses(cfg, cfg.select_patches(args.patches))
    table = box_responses(cfg, responses, controls)
    table.to_csv(out / "box_responses.csv", index=False)
    retained = table[table["retained"]].sort_values("p")
    write_json({
        "n_tests": table.attrs["n_tests"],
        "n_abs_t_above_threshold": int((table.loc[~table["dry_season"], "t"].abs()
                                        >= cfg["atlas"]["t_threshold"]).sum()),
        "expected_by_chance": table.attrs["expected_by_chance"],
        "retained_links": retained.to_dict("records"),
    }, out / "box_responses_summary.json")
    for var in cfg.variables:
        box_matrix(table, var, out / "figures" / f"box_matrix_{var}.png", list(cfg.seasons))
    print(retained[["variable", "patch", "region", "season", "response_per_k", "t", "p"]]
          .to_string(index=False))


def cmd_field_significance(cfg: Config, args) -> None:
    out = cfg.path("results_dir") / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    controls = load_controls(cfg)
    responses = load_responses(cfg, cfg.select_patches(args.patches))
    table = field_significance(cfg, responses, controls, cfg.patches)
    table.to_csv(out / "field_significance.csv", index=False)
    ratio = noise_ratio(responses, controls, cfg.amplitude)
    ratio.to_csv(out / "noise_ratio.csv", index=False)
    print(table.sort_values("p").head(25).to_string(index=False))
    print()
    print(ratio.to_string(index=False))


def cmd_gridpoint_fdr(cfg: Config, args) -> None:
    out = cfg.path("results_dir") / "atlas" / "gridpoint"
    out.mkdir(parents=True, exist_ok=True)
    responses = load_responses(cfg, cfg.select_patches(args.patches), min_members=args.min_members)
    table, masks = gridpoint_fdr(cfg, responses, cfg.patches)
    table.to_csv(out / "gridpoint_fdr.csv", index=False)
    masks.to_netcdf(out / "gridpoint_fdr_masks.nc")
    for patch in responses["patch"].values:
        mean = responses.sel(patch=patch).mean("member")
        for var in responses.data_vars:
            seasons = mean["season"].values
            fields = {f"{patch} {var} {s}": mean[var].sel(season=s) for s in seasons}
            sig = {f"{patch} {var} {s}": masks[f"{patch}_{var}"].sel(season=s) for s in seasons}
            boxes = {k: [cfg.patches[str(patch)].box] for k in fields}
            response_maps(fields, sig, UNITS.get(var, ""), out / f"map_{patch}_{var}.png", boxes=boxes)
    print(table.sort_values("remote_area_significant_pct", ascending=False).head(20).to_string(index=False))


def cmd_propagation(cfg: Config, args) -> None:
    pc = cfg["propagation"]
    patches = cfg.select_patches(args.patches)
    if not args.analysis_only:
        execute_all(cfg, plan_propagation(cfg, patches, int(pc["members"])))
    out = cfg.path("results_dir") / "propagation"
    out.mkdir(parents=True, exist_ok=True)
    band = tuple(pc["band_lat"])
    summary = {}
    for patch in patches:
        daily = load_daily_responses(cfg, patch)
        pres = remove_band_mean(daily["PRESsfc"], band)
        series = regional_timeseries(cfg, pres, list(cfg["propagation_regions"]))
        table = arrival_table(cfg, series)
        table.to_csv(out / f"arrival_{patch.name}.csv", index=False)
        day = member_decorrelation_day(daily["PRESsfc"], band, float(pc["member_correlation_threshold"]))
        summary[patch.name] = {"member_decorrelation_day": day, "regions": table.to_dict("records")}
        for var in ("PRESsfc", "PRATEsfc"):
            field = pres if var == "PRESsfc" else daily[var]
            hovmoller_plot(hovmoller(field.mean("member"), band), UNITS[var],
                           out / f"hovmoller_{patch.name}_{var}.png", f"{patch.name} {var}")
        regional_series_plot(series, UNITS["PRESsfc"], out / f"regional_series_{patch.name}.png")
        print(patch.name, "member decorrelation day:", day)
        print(table.to_string(index=False))
    write_json(summary, out / "propagation_summary.json")


def cmd_download_observations(cfg: Config, args) -> None:
    o = cfg["observations"]
    out = cfg.path("observations_dir")
    out.mkdir(parents=True, exist_ok=True)
    for key, url in NOAA_URLS.items():
        dst = out / o[key]
        if not dst.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, dst)
    dst = out / o["pressure_file"]
    if args.skip_era5 or dst.exists():
        return
    import cdsapi
    years = [str(y) for y in range(o["period"][0], o["period"][1] + 1)]
    cdsapi.Client().retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {"product_type": ["monthly_averaged_reanalysis"], "variable": ["surface_pressure"],
         "year": years, "month": [f"{m:02d}" for m in range(1, 13)], "time": ["00:00"],
         "grid": [1.0, 1.0], "data_format": "netcdf", "download_format": "unarchived"},
        str(dst))


def cmd_observational_benchmark(cfg: Config, args) -> None:
    o = cfg["observations"]
    obs_dir = cfg.path("observations_dir")
    out = cfg.path("results_dir") / "observations"
    out.mkdir(parents=True, exist_ok=True)
    sst = open_monthly_field(obs_dir / o["sst_file"], ["sst"])
    domain = Box("domain", tuple(o["pattern_domain"]["lat"]), tuple(o["pattern_domain"]["lon"]))
    summary = []
    for bench in cfg["benchmarks"]:
        kinds = [bench["field"]]
        if args.with_control and bench["field"] == "pressure":
            kinds.append("pressure_control")
        patch = cfg.patches[bench["patch"]]
        months = cfg.seasons[bench["season"]]
        model = load_responses(cfg, [patch]).sel(patch=patch.name, season=bench["season"]).mean("member")
        for kind in kinds:
            file_key, names, model_var, scale, units = OBS_FIELDS[kind]
            field = open_monthly_field(obs_dir / o[file_key], names) * scale
            reg = observed_green_function(cfg, patch, months, field, sst)
            table = compare_regions(cfg, model[model_var], reg, bench["regions"])
            tag = f"{patch.name}_{bench['season']}_{kind}"
            table.to_csv(out / f"benchmark_{tag}.csv", index=False)
            for k, ds in reg.items():
                ds.to_netcdf(out / f"regression_{tag}_{k}.nc")
            r_raw = pattern_correlation(model[model_var], reg["raw"]["slope"], domain)
            r_enso = pattern_correlation(model[model_var], reg["enso_removed"]["slope"], domain)
            summary.append(dict(benchmark=tag, n_years=reg["raw"].attrs["n_years"],
                                index_nino34_correlation=reg["raw"].attrs["index_nino34_correlation"],
                                pattern_correlation_raw=r_raw, pattern_correlation_enso_removed=r_enso))
            response_maps(
                {"ACE2": model[model_var], "Observed": reg["raw"]["slope"],
                 "Observed, ENSO removed": reg["enso_removed"]["slope"]},
                {"Observed": reg["raw"]["fdr_significant"],
                 "Observed, ENSO removed": reg["enso_removed"]["fdr_significant"]},
                units, out / f"benchmark_{tag}.png", ncols=3)
            print(tag)
            print(table.to_string(index=False))
            print(f"pattern correlation: raw {r_raw:+.2f}, ENSO removed {r_enso:+.2f}\n")
    write_json(summary, out / "benchmark_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="experiment YAML file ")
    common.add_argument("--patches", default=None, help="comma-separated patch names (default: all)")
    common.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("write-config", parents=[common], help="write the default configuration")
    p.add_argument("output", nargs="?", default="experiment.yaml")
    p.set_defaults(func=cmd_write_config)
    p = sub.add_parser("check", parents=[common], help="test the ACE2 installation")
    p.add_argument("--days", type=int, default=31)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("atlas", parents=[common], help="run control and paired patch simulations")
    p.add_argument("--members", type=int, default=None)
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_atlas)
    sub.add_parser("box-responses", parents=[common], help="regional responses with FDR").set_defaults(
        func=cmd_box_responses)
    sub.add_parser("field-significance", parents=[common], help="remote field significance").set_defaults(
        func=cmd_field_significance)
    p = sub.add_parser("gridpoint-fdr", parents=[common], help="grid-point FDR maps")
    p.add_argument("--min-members", type=int, default=3)
    p.set_defaults(func=cmd_gridpoint_fdr)
    p = sub.add_parser("propagation", parents=[common], help="daily evolution after onset")
    p.add_argument("--analysis-only", action="store_true")
    p.set_defaults(func=cmd_propagation)
    p = sub.add_parser("download-observations", parents=[common], help="NOAA and ERA5 data")
    p.add_argument("--skip-era5", action="store_true")
    p.set_defaults(func=cmd_download_observations)
    p = sub.add_parser("observational-benchmark", parents=[common], help="model versus observations")
    p.add_argument("--with-control", action="store_true")
    p.set_defaults(func=cmd_observational_benchmark)

    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command != "write-config":
        setup_logging(cfg, args.command, args.verbose)
    args.func(cfg, args)


if __name__ == "__main__":
    main()
