"""End-to-end main_v04 runs on the HFv4.0 LowerColorado test case with data assimilation."""
from pathlib import Path

import numpy as np
import pytest
import yaml

import nwm_routing.__main__ as nwm_main

_case = Path(__file__).parents[3].joinpath("test", "LowerColorado_TX_v4")


def _run(monkeypatch, tmp_path, edit):
    """Run main_v04 on an edited copy of the DA test config; return each loop's results."""
    config = yaml.safe_load(_case.joinpath("test_AnA_V4_HYFeature.yaml").read_text())
    config["compute_parameters"]["cpu_pool"] = 1
    edit(config["compute_parameters"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    loops = []
    nwm_route = nwm_main.nwm_route

    def capture(*args, **kwargs):
        out = nwm_route(*args, **kwargs)
        loops.append(out[0])
        return out

    monkeypatch.setattr(nwm_main, "nwm_route", capture)
    monkeypatch.chdir(_case)
    nwm_main.main_v04(["-f", str(path)])
    return loops


@pytest.mark.parametrize("section", ["streamflow_da", "reservoir_da",
                                     "reservoir_persistence_da", "reservoir_rfc_da"])
def test_missing_da_section(monkeypatch, tmp_path, section):
    def edit(compute):
        da = compute["data_assimilation_parameters"]
        if section in da:
            del da[section]
        else:
            del da["reservoir_da"][section]
        compute["forcing_parameters"]["nts"] = 12

    assert len(_run(monkeypatch, tmp_path, edit)) == 1


def test_usgs_reservoir_persistence_several_loops(monkeypatch, tmp_path):
    # No lake in this domain has a USGS gage; the loop update used to fail on that.
    def edit(compute):
        compute["forcing_parameters"]["max_loop_size"] = 6

    assert len(_run(monkeypatch, tmp_path, edit)) == 4


def test_usgs_reservoir_observations_refresh_without_nudging(monkeypatch, tmp_path):
    # Put gage 08151500 on the outlet of lake 5654592, so that the lake has a USGS gage.
    import troute.HYFeaturesNetwork as hyf
    read_geopkg = hyf.read_geopkg

    def moved_gage(*args, **kwargs):
        flowpaths, lakes, hydrolocations, *rest = read_geopkg(*args, **kwargs)
        hydrolocations = hydrolocations.copy()
        on_gage = hydrolocations["hl_reference"].astype(str).str.contains("nwis-08151500")
        hydrolocations.loc[on_gage, "flowpath_id"] = "fp-599500"
        return (flowpaths, lakes, hydrolocations, *rest)

    monkeypatch.setattr(hyf, "read_geopkg", moved_gage)

    def edit(compute):
        compute["forcing_parameters"]["max_loop_size"] = 6
        da = compute["data_assimilation_parameters"]
        da["streamflow_da"]["streamflow_nudging"] = False
        da["reservoir_da"]["reservoir_persistence_da"]["reservoir_persistence_usace"] = False
        da["reservoir_da"]["reservoir_rfc_da"] = {"reservoir_rfc_forecasts": False}

    persisted = []
    for results in _run(monkeypatch, tmp_path, edit):
        usgs = [r[4] for r in results if 5654592 in r[4][0]]
        persisted.append(float(usgs[0][2][0]))
    # Observations change during the day, so the persisted release must change too.
    assert persisted[0] == pytest.approx(1.076046, rel=1e-6)
    assert len(set(np.round(persisted, 4))) > 1
