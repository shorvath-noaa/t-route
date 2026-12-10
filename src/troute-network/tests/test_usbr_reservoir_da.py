"""Tests for USBR reservoir persistence DA (reservoir type 7).

The HFv4.0 test domain has no usbr- hydrolocations, so the tests add them in memory
and write synthetic USBR TimeSlice files to a temporary folder.
"""
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pandas as pd
import pytest

import troute.HYFeaturesNetwork as hyf
from troute import nhd_io
from troute.DataAssimilation import _create_reservoir_df
from troute.HYFeaturesNetwork import HYFeaturesNetwork
from troute.hyfeature_network_utilities import build_da_sets
from troute.routing.compute import compute_nhd_routing_v02

_lower_colorado = Path(__file__).parents[3].joinpath("test", "LowerColorado_TX_v4")

USBR_LAKE = 5654592       # lake with no gage in the test domain, outlet fp-599500
USBR_LAKE_FP = "fp-599500"
SHARED_LAKE = 5655274     # outlet fp-600556, used for two-gage cases
SHARED_LAKE_FP = "fp-600556"
RFC_LAKE = 120053389      # carries rfc-SAGT2 on fp-601060
RFC_LAKE_FP = "fp-601060"
T0 = datetime(2023, 4, 1)


def _write_timeslice(folder, stamp, stations, discharge, units="m^3/s", dtype="f4"):
    """Write one TimeSlice file in the USGS layout and return its name."""
    name = stamp.strftime("%Y-%m-%d_%H:%M:%S") + ".15min.usbrTimeSlice.ncdf"
    with netCDF4.Dataset(Path(folder, name), "w") as ds:
        ds.createDimension("stationIdInd", None)
        ds.createDimension("stationIdStrLen", 15)
        ds.createDimension("timeStrLen", 19)
        sid = ds.createVariable("stationId", "S1", ("stationIdInd", "stationIdStrLen"))
        tim = ds.createVariable("time", "S1", ("stationIdInd", "timeStrLen"))
        q = ds.createVariable("discharge", dtype, ("stationIdInd",))
        if units is not None:
            q.units = units
        qual = ds.createVariable("discharge_quality", "i2", ("stationIdInd",))
        # Character arrays built directly; netCDF4.stringtochar output fails to assign
        # in some netCDF4 versions (1.7.4).
        sid[:] = np.array([list(s.ljust(15)) for s in stations], dtype="S1")
        tim[:] = np.array([list(stamp.strftime("%Y-%m-%d_%H:%M:%S"))] * len(stations), dtype="S1")
        q[:] = np.asarray(discharge)
        qual[:] = 100
    return name


def _da_parameters(usgs=False, usbr=False, rfc=False):
    return {
        "streamflow_da": {"streamflow_nudging": False},
        "reservoir_da": {
            "reservoir_persistence_da": {
                "reservoir_persistence_usgs": usgs,
                "reservoir_persistence_usace": False,
                "reservoir_persistence_usbr": usbr,
            },
            "reservoir_rfc_da": {"reservoir_rfc_forecasts": rfc},
        },
    }


def _build_network(monkeypatch, da_parameters, extra_gages=(), mode="flowpath"):
    """Build the network with extra gage hydrolocations (flowpath_id, hl_reference)."""
    original = hyf.read_geopkg

    def read_geopkg(*args, **kwargs):
        flowpaths, lakes, hydrolocations, *rest = original(*args, **kwargs)
        if extra_gages:
            extra = pd.DataFrame(extra_gages, columns=["flowpath_id", "hl_reference"])
            extra["hl_class"] = "gage"
            hydrolocations = pd.concat([hydrolocations, extra], ignore_index=True)
        return (flowpaths, lakes, hydrolocations, *rest)

    monkeypatch.setattr(hyf, "read_geopkg", read_geopkg)
    columns = {
        "key": f"{mode}_id", "downstream": f"{mode}_toid", "dx": "lengthm", "n": "n",
        "ncc": "nCC", "s0": "So", "bw": "BtmWdth", "waterbody": "lake_id", "tw": "TopWdth",
        "twcc": "TopWdthCC", "musk": "MusK", "musx": "MusX", "cs": "ChSlp", "alt": "alt",
    }
    network = HYFeaturesNetwork(
        {"geo_file_path": _lower_colorado.joinpath("domain", "LowerColorado_HFv4.gpkg"),
         "columns": columns, "waterbody_null_code": -9999, "terminal_code": 0},
        {"break_network_at_waterbodies": True},
        da_parameters,
        {"start_datetime": T0},
        {"cpu_pool": 1, "data_assimilation_parameters": da_parameters},
        {"qlat_input_folder": _lower_colorado.joinpath("channel_forcing"),
         "qlat_input_file": "LowerColorado_forcing_20230401.nc", "qlat_file_pattern_filter": "*NEXOUT",
         "dt": 300, "nts": 40, "qts_subdivisions": 12, "max_loop_size": 24},
        hybrid_parameters={}, preprocessing_parameters={}, output_parameters={},
        verbose=False, showtiming=False,
    )
    run_sets = network.build_forcing_sets()
    network.assemble_forcings(run_sets[0])
    return network


def _types(network):
    return network.waterbody_types_dataframe["reservoir_type"]


# Crosswalk and type assignment

@pytest.mark.parametrize("mode", ["flowpath", "flowline"])
def test_usbr_gage_makes_type_7(monkeypatch, mode):
    network = _build_network(monkeypatch, _da_parameters(usbr=True),
                             [(USBR_LAKE_FP, "usbr-491")], mode)
    assert _types(network)[USBR_LAKE] == 7
    assert (_types(network) == 7).sum() == 1
    crosswalk = network.usbr_lake_gage_crosswalk
    assert list(crosswalk.index) == [USBR_LAKE]
    assert crosswalk.loc[USBR_LAKE, "usbr_gage_id"] == "491"
    # usbr gages stay out of the nudging crosswalk
    assert "491" not in network.gages.get("gages", {}).values()


def test_rfc_and_usgs_take_priority(monkeypatch):
    gages = [(RFC_LAKE_FP, "usbr-100"), (SHARED_LAKE_FP, "nwis-08150000|usbr-200")]
    network = _build_network(monkeypatch, _da_parameters(usgs=True, usbr=True, rfc=True), gages)
    assert _types(network)[RFC_LAKE] == 4
    assert _types(network)[SHARED_LAKE] == 2


def test_usbr_used_when_usgs_off(monkeypatch):
    gages = [(SHARED_LAKE_FP, "nwis-08150000|usbr-200")]
    network = _build_network(monkeypatch, _da_parameters(usbr=True), gages)
    assert _types(network)[SHARED_LAKE] == 7


def test_two_usbr_gages_on_one_lake(monkeypatch, caplog):
    gages = [(SHARED_LAKE_FP, "usbr-300|usbr-200")]
    with caplog.at_level(logging.WARNING):
        network = _build_network(monkeypatch, _da_parameters(usbr=True), gages)
    assert network.usbr_lake_gage_crosswalk.loc[SHARED_LAKE, "usbr_gage_id"] == "200"
    assert "more than one USBR gage" in caplog.text and "300" in caplog.text


def test_flag_on_without_usbr_gages_warns(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        network = _build_network(monkeypatch, _da_parameters(usbr=True))
    assert "no usbr gages on lakes" in caplog.text
    assert not (_types(network) == 7).any()
    assert network.usbr_lake_gage_crosswalk.empty


def test_flag_off_ignores_usbr_gages(monkeypatch):
    network = _build_network(monkeypatch, _da_parameters(), [(USBR_LAKE_FP, "usbr-491")])
    assert not (_types(network) == 7).any()


# Routing

def _route(network, types, obs, usace=False):
    """Route the test window; obs (lake x 15-min columns) go to USACE or USBR inputs."""
    params = pd.DataFrame(
        {"update_time": 0.0, "prev_persisted_outflow": np.nan,
         "persistence_update_time": 0.0, "persistence_index": 0.0},
        index=obs.index)
    empty = pd.DataFrame()
    usace_df, usace_param = (obs, params) if usace else (empty, empty)
    usbr_df, usbr_param = (empty, empty) if usace else (obs, params)
    results, _ = compute_nhd_routing_v02(
        network.connections, network.reverse_network, network.waterbody_connections,
        network.reaches_by_tailwater, "V02-structured", "by-network", 1, None,
        network.t0, 300, 40, 12, network.independent_networks, network.dataframe,
        network.q0, network.qlateral,
        empty, empty,               # usgs_df, lastobs_df
        empty, empty,               # reservoir_usgs_df, param
        usace_df, usace_param,      # reservoir_usace_df, param
        empty, empty,               # reservoir_rfc_df, param
        empty, empty, empty,        # great lakes
        {}, True, False,
        network.waterbody_dataframe, _da_parameters(usbr=True), types,
        network.waterbody_type_specified, {},
        reservoir_usbr_df=usbr_df, reservoir_usbr_param_df=usbr_param,
    )
    return results


def _lake_outflow(results, lake):
    for r in results:
        hit = np.flatnonzero(r[0] == lake)
        if hit.size:
            return r, r[1][hit[0], 0::3]
    raise KeyError(lake)


@pytest.fixture
def usbr_network(monkeypatch):
    return _build_network(monkeypatch, _da_parameters(usbr=True), [(USBR_LAKE_FP, "usbr-491")])


def _obs(values):
    columns = pd.date_range(T0, periods=len(values), freq="15min")
    return pd.DataFrame([values], index=[USBR_LAKE], columns=columns, dtype="float64")


def test_usbr_matches_usace(usbr_network):
    obs = _obs([3.0] * 4 + [np.nan] * 10)
    types = usbr_network.waterbody_types_dataframe.copy()
    as_usbr = _route(usbr_network, types.copy(), obs)
    types.loc[USBR_LAKE, "reservoir_type"] = 3
    as_usace = _route(usbr_network, types, obs, usace=True)

    key = lambda r: int(r[0].min())
    for a, b in zip(sorted(as_usbr, key=key), sorted(as_usace, key=key)):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        for x, y in zip(a[10], b[5]):
            np.testing.assert_array_equal(x, y)
    r, _ = _lake_outflow(as_usbr, USBR_LAKE)
    assert list(r[10][0]) == [USBR_LAKE]
    assert len(r[5][0]) == 0


def test_usbr_outflow_persists(usbr_network):
    types = usbr_network.waterbody_types_dataframe
    _, open_loop = _lake_outflow(_route(usbr_network, types.copy(), _obs([np.nan] * 14)), USBR_LAKE)
    # one observation at t0, none afterwards: held for the whole window
    r, outflow = _lake_outflow(_route(usbr_network, types.copy(), _obs([3.0] + [np.nan] * 13)), USBR_LAKE)
    np.testing.assert_allclose(outflow, 3.0, rtol=1e-6)
    assert not np.allclose(open_loop, 3.0)
    assert r[10][2][0] == pytest.approx(3.0)


# Run sets, reader and units

def test_build_da_sets_usbr_only(tmp_path):
    # sparse folder: one file per day
    _write_timeslice(tmp_path, datetime(2023, 4, 1), ["491"], [5.0])
    _write_timeslice(tmp_path, datetime(2023, 4, 2), ["491"], [6.0])
    params = _da_parameters(usbr=True)
    params["usbr_timeslices_folder"] = tmp_path
    run_sets = [{"timestamps": (datetime(2023, 4, 1, 1), datetime(2023, 4, 1, 12))},
                {"timestamps": (datetime(2023, 4, 1, 13), datetime(2023, 4, 2, 0))}]
    da_sets = build_da_sets(params, run_sets, T0)
    assert da_sets[0]["usbr_timeslice_files"] == ["2023-04-01_00:00:00.15min.usbrTimeSlice.ncdf"]
    assert da_sets[1]["usbr_timeslice_files"] == ["2023-04-02_00:00:00.15min.usbrTimeSlice.ncdf"]

    params["reservoir_da"]["reservoir_persistence_da"]["reservoir_persistence_usbr"] = False
    assert all("usbr_timeslice_files" not in s for s in build_da_sets(params, run_sets, T0))


@pytest.mark.parametrize("units, expected", [
    ("ft^3/s", 2.8316846592),
    ("ft3 s-1", 2.8316846592),
    ("cfs", 2.8316846592),
    ("m^3/s", 100.0),
    (None, 100.0),
])
def test_read_timeslice_units(tmp_path, units, expected):
    name = _write_timeslice(tmp_path, T0, ["491"], [100], units=units, dtype="i8")
    obs, _ = nhd_io._read_timeslice_file(tmp_path / name)
    assert obs.loc["491"].iloc[0] == pytest.approx(expected, rel=1e-12)


def test_create_reservoir_df_usbr(tmp_path):
    files = [_write_timeslice(tmp_path, T0, ["491", "999"], [100, 50], units="ft^3/s", dtype="i8")]
    crosswalk = pd.DataFrame({"usbr_gage_id": ["491"]},
                             index=pd.Index([USBR_LAKE], name="usbr_lake_id"))
    obs, params = _create_reservoir_df(
        {"usbr_timeslices_folder": tmp_path}, {}, {}, {"cpu_pool": 1},
        SimpleNamespace(t0=T0), {"usbr_timeslice_files": files}, crosswalk, "usbr")
    assert list(obs.index) == [USBR_LAKE]
    assert obs.columns[0] == pd.Timestamp(T0)
    assert obs.iloc[0, 0] == pytest.approx(2.8316846592)
    assert list(params.index) == [USBR_LAKE]


def test_create_reservoir_df_without_usbr_lakes(tmp_path):
    files = [_write_timeslice(tmp_path, T0, ["491"], [100], units="ft^3/s", dtype="i8")]
    obs, params = _create_reservoir_df(
        {"usbr_timeslices_folder": tmp_path}, {}, {}, {"cpu_pool": 1},
        SimpleNamespace(t0=T0), {"usbr_timeslice_files": files}, pd.DataFrame(), "usbr")
    assert obs.empty and params.empty
