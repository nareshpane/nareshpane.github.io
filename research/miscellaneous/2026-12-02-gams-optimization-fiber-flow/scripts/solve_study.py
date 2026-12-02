"""Prepare GAMS includes, execute CPLEX where available and independently verify with SciPy HiGHS."""

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog

from construct_baseline import reconstruct

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIBRES = ("chips", "fines", "bark")
FREIGHT = {
    "nonfuel_loaded_cad_km": 1.42, "nonfuel_empty_cad_km": 1.28,
    "loaded_l_km": 0.42, "empty_l_km": 0.33, "handling_cad_trip": 125.0,
    "dry_co2_kg_per_l": 2.681, "wet_weight_limit_t": 24.0, "box_m3": 95.0,
    "specs": {"chips": [0.46, 0.34], "fines": [0.36, 0.23], "bark": [0.52, 0.30]},
    "us_border_cad_fixed": 65.0, "us_documentation_usd": 100.0, "CAD_per_USD": 1.40,
    "max_external_wet_payload_t": 23.0, "external_ab_handling_cad": 35.0,
}
DECAYS = {"BC": [80, 150, 260], "ON": [115, 200, 340]}


@dataclass
class Solution:
    flows: np.ndarray
    throughput: float
    supply_used: np.ndarray
    demand_served: np.ndarray
    objective: float
    iterations: int


class Case:
    def __init__(self, province, facilities, routes, parameters, *, extended=False, supply=1.0, demand=1.0,
                 fuel=1.0, payload_scale=1.0, closure=None, carbon=0.0):
        self.province = province
        self.extended = extended
        take = (facilities.study_province == province) & (extended | (facilities.province == province))
        self.facilities = facilities[take].set_index("facility_id")
        origins = self.facilities[self.facilities.facility_type == "sawmill"]
        destinations = self.facilities[self.facilities.facility_type != "sawmill"]
        self.source_keys = [(i, k) for i in origins.index for k in FIBRES]
        self.demand_keys = [(j, k) for j in destinations.index for k in FIBRES if destinations.at[j, f"demand_{k}"] > 0]
        self.source = np.array([origins.at[i, f"supply_{k}"] * supply for i, k in self.source_keys])
        self.demand = np.array([destinations.at[j, f"demand_{k}"] * (0 if j == closure else demand)
                                for j, k in self.demand_keys])
        rows = []
        for route in routes[routes.eligible & (routes.study_province == province)].itertuples(index=False):
            i, j = route.origin, route.destination
            if j not in destinations.index:
                continue
            origin, destination = origins.loc[i], destinations.loc[j]
            terrain = 1.16 if province == "BC" and origin.region in ("Thompson-Okanagan", "Kootenays") else 1.0
            l_km, e_km = route.loaded_km, route.empty_km
            litres = terrain * (FREIGHT["loaded_l_km"] * l_km + FREIGHT["empty_l_km"] * e_km)
            fuel_price = parameters["diesel_cad_l"][province] * fuel
            fixed = FREIGHT["handling_cad_trip"]
            if destination.country == "US":
                fixed += FREIGHT["us_border_cad_fixed"] + FREIGHT["us_documentation_usd"] * FREIGHT["CAD_per_USD"]
            elif destination.province == "AB":
                fixed += FREIGHT["external_ab_handling_cad"]
            for k in FIBRES:
                if (j, k) not in self.demand_keys:
                    continue
                moisture, wet_density = FREIGHT["specs"][k]
                weight = FREIGHT["max_external_wet_payload_t"] if route.configuration == "extended" else FREIGHT["wet_weight_limit_t"]
                payload = (1 - moisture) * min(weight, FREIGHT["box_m3"] * wet_density) * payload_scale
                freight = (FREIGHT["nonfuel_loaded_cad_km"] * l_km + FREIGHT["nonfuel_empty_cad_km"] * e_km +
                           litres * fuel_price + fixed) / payload
                emissions = litres * FREIGHT["dry_co2_kg_per_l"] / 1000 / payload
                rows.append({
                    "arc_id": f"a_{i}_{j}_{k}", "route_id": route.route_id, "origin": i, "destination": j, "fibre": k,
                    "loaded_km": l_km, "empty_km": e_km, "payload_odmt": payload,
                    "cost_cad_odmt": freight, "diesel_l_odmt": litres / payload, "co2_t_odmt": emissions,
                    "objective_cad_odmt": freight + carbon * emissions, "scope": route.configuration,
                    "route_method": route.method, "cost_observation_status": "modelled engineering estimate",
                })
        self.arcs = pd.DataFrame(rows)
        self.source_index = np.array([self.source_keys.index((i, k)) for i, k in zip(self.arcs.origin, self.arcs.fibre)])
        self.demand_index = np.array([self.demand_keys.index((j, k)) for j, k in zip(self.arcs.destination, self.arcs.fibre)])
        self.lhs = np.vstack((np.arange(len(self.source))[:, None] == self.source_index,
                              np.arange(len(self.demand))[:, None] == self.demand_index))
        self.rhs = np.r_[self.source, self.demand]
        self.cap = np.minimum(self.source[self.source_index], self.demand[self.demand_index])
        self.arcs["cap_odmt"] = self.cap
        self.ones = np.ones(len(self.arcs))

    def wrap(self, x, objective, iterations):
        return Solution(x, float(np.sum(x)), np.bincount(self.source_index, weights=x, minlength=len(self.source)),
                        np.bincount(self.demand_index, weights=x, minlength=len(self.demand)),
                        float(objective), int(iterations))

    def solve(self, lower=None, alternate=None, target=None):
        lower = np.zeros(len(self.arcs)) if lower is None else lower
        bounds = list(zip(np.zeros(len(self.arcs)), self.cap - lower))
        rhs = self.rhs - self.lhs @ lower
        if target is None:
            maximum = linprog(-self.ones, A_ub=self.lhs, b_ub=rhs, bounds=bounds, method="highs")
            if not maximum.success:
                raise ValueError(maximum.message)
            target = -maximum.fun + lower.sum()
        cost = self.arcs.objective_cad_odmt.to_numpy() if alternate is None else alternate
        lp = linprog(cost, A_ub=self.lhs, b_ub=rhs, A_eq=[self.ones], b_eq=[target - lower.sum()],
                     bounds=bounds, method="highs")
        if not lp.success:
            raise ValueError(lp.message)
        return self.wrap(lp.x + lower, lp.fun + cost @ lower, lp.nit)

    def report(self, flow):
        arcs = self.arcs
        moved = float(flow.sum())
        tkm = float(flow @ arcs.loaded_km.to_numpy())
        trucks = flow / arcs.payload_odmt.to_numpy()
        return {
            "supply": float(self.source.sum()), "demand": float(self.demand.sum()), "allocated": moved,
            "unused": max(0, float(self.source.sum()) - moved), "unmet": max(0, float(self.demand.sum()) - moved),
            "cost": float(flow @ arcs.cost_cad_odmt.to_numpy()), "tonne_km": tkm,
            "haul": tkm / moved if moved else 0, "truckloads": float(trucks.sum()),
            "vehicle_km": float(trucks @ (arcs.loaded_km + arcs.empty_km).to_numpy()),
            "emissions": float(flow @ arcs.co2_t_odmt.to_numpy()),
            "links": int(arcs.loc[flow > 0.01, "route_id"].nunique()),
            "external": float(flow @ (arcs.scope == "extended").to_numpy()),
        }


def gams_executable(explicit):
    if explicit:
        return str(Path(explicit).resolve())
    path = shutil.which("gams")
    if path:
        return path
    if importlib.util.find_spec("gamspy_base") is not None:
        import gamspy_base
        exe = Path(gamspy_base.directory) / ("gams.exe" if (Path(gamspy_base.directory) / "gams.exe").exists() else "gams")
        if exe.exists():
            return str(exe)
    return None


def write_include(case, filename, lower=None):
    def declaration(label, records):
        data = ",\n  ".join(records)
        return f"{label} /\n  {data}\n/;\n"

    def parameter(label, keys, values):
        return declaration(f"Parameter {label}", (f"{k} {v:.12g}" for k, v in zip(keys, values)))

    arcs = case.arcs
    ids = arcs.arc_id.tolist()
    strings = ["* Generated by scripts/solve_study.py. Units are ODMT and CAD.\n",
               declaration("Set i", dict.fromkeys(i for i, _ in case.source_keys)),
               declaration("Set j", dict.fromkeys(j for j, _ in case.demand_keys)),
               declaration("Set k", FIBRES), declaration("Set a", ids),
               declaration("Set akSource(a,i,k)", (f"{a}.{i}.{k}" for a, i, k in zip(ids, arcs.origin, arcs.fibre))),
               declaration("Set akDestination(a,j,k)", (f"{a}.{j}.{k}" for a, j, k in zip(ids, arcs.destination, arcs.fibre))),
               parameter("s(i,k)", (".".join(key) for key in case.source_keys), case.source),
               parameter("d(j,k)", (".".join(key) for key in case.demand_keys), case.demand),
               parameter("capacity(a)", ids, case.cap), parameter("freight(a)", ids, arcs.cost_cad_odmt),
               parameter("objectiveCost(a)", ids, arcs.objective_cad_odmt),
               parameter("payload(a)", ids, arcs.payload_odmt),
               parameter("retained(a)", ids, np.zeros(len(arcs)) if lower is None else lower)]
    (MODELS / filename).write_text("\n".join(strings), encoding="ascii")


def run_gams(exe, model, label, extra=()):
    arguments = [exe, f"models/{model}.gms", "lo=3", f"o=results/{label}.lst",
                 f"--output=results/{label}.csv", *extra]
    process = subprocess.run(arguments, cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=100)
    def scrub(report):
        report = report.replace(str(ROOT) + "\\", "").replace(str(Path(exe).parent), "<GAMS runtime>")
        return "\n".join(line for line in report.splitlines()
                         if not any(mark in line.lower() for mark in ("license", "gamslice", "dc0000"))
                         and not re.search(r"^\s+(?:[0-9a-f]{8}-[0-9a-f-]{4,}|v:\d+)\s*$", line, re.I))

    useful = scrub(process.stdout + process.stderr).splitlines()
    (RESULTS / f"{label}.log").write_text("\n".join(useful) + "\n", encoding="utf8")
    listing = RESULTS / f"{label}.lst"
    if listing.exists():
        listing.write_text(scrub(listing.read_text(errors="replace")) + "\n", encoding="utf8")
    if process.returncode:
        raise RuntimeError(f"GAMS exited {process.returncode}; see {label}.lst\n" + "\n".join(useful[-22:]))
    if model == "introductory_transport":
        return None
    return pd.read_csv(RESULTS / f"{label}.csv", keep_default_na=False)


def validate(case, chosen, independent, reference, entropy, status):
    flow = chosen.flows
    fitted = case.lhs @ reference
    ref_cost = case.report(reference)["cost"]
    objective = float(case.arcs.objective_cad_odmt @ flow)
    error = {
        "source_violation_odmt": float(np.max(np.maximum(chosen.supply_used - case.source, 0))),
        "demand_violation_odmt": float(np.max(np.maximum(chosen.demand_served - case.demand, 0))),
        "bound_violation_odmt": float(max(0, np.max(flow - case.cap), -np.min(flow))),
        "reference_violation_odmt": float(max(0, np.max(fitted - case.rhs), abs(reference.sum() - chosen.throughput))),
        "same_throughput_difference_odmt": abs(chosen.throughput - independent.throughput),
        "gams_highs_difference_cad": abs(objective - independent.objective) if status else None,
        "export_recalculation_difference_cad": abs(objective - chosen.objective),
        "cost_order": ref_cost >= objective - 0.02,
        "entropy_iterations": entropy[1], "entropy_balance_residual_odmt": entropy[2], "support_rounds": entropy[3],
        "solver_status": status,
    }
    checked = [v for k, v in error.items() if "violation" in k or k == "same_throughput_difference_odmt"]
    scale_tolerance = max(0.02, 1e-8 * objective)
    assert max(checked) < 0.005 and error["cost_order"], error
    assert error["export_recalculation_difference_cad"] <= scale_tolerance, error
    if error["gams_highs_difference_cad"] is not None:
        assert error["gams_highs_difference_cad"] <= scale_tolerance, error
    return error


def bundles(province, facilities, routes, parameters, exe):
    factory = lambda **kw: Case(province, facilities, routes, parameters, **kw)
    domestic, external = factory(), factory(extended=True)
    scenarios, summary, tables = [], {}, {}
    code = province.lower()
    for scope, case, entry in (("domestic", domestic, {"BC": "british_columbia", "ON": "ontario"}[province]),
                               ("extended", external, "cross_border")):
        label = f"{code}-{scope}"
        write_include(case, f"{label}.inc")
        independent = case.solve()
        status = {}
        result = independent
        if exe:
            export = run_gams(exe, entry, label + "-gams", [f"--inputs=models/{label}.inc"])
            exported = export[export.record == "arc"].set_index("id")
            chosen = exported.loc[case.arcs.arc_id, "level"].to_numpy()
            status = export[export.record == "status"].set_index("id").level.to_dict()
            reported = float(export.loc[(export.record == "total") & (export.id == "objective"), "level"].iloc[0])
            result = case.wrap(chosen, reported, status["iterations"])
        entropy = reconstruct(case, independent, DECAYS[province][1])
        ref = entropy[0]
        audit = validate(case, result, independent, ref, entropy, status)
        alternatives = {str(decay): case.report(reconstruct(case, independent, decay)[0])
                        for decay in DECAYS[province]}
        # A deterministic alternate objective probes the optimum face to look for multiple allocations.
        objective = case.arcs.objective_cad_odmt.to_numpy()
        probe = linprog(np.linspace(-1, 1, len(ref)), A_ub=case.lhs, b_ub=case.rhs,
                        A_eq=np.vstack((case.ones, objective)), b_eq=[independent.throughput, independent.objective],
                        bounds=list(zip(np.zeros(len(ref)), case.cap)), method="highs")
        audit["max_odmt_shift_on_probed_equal_cost_face"] = float(np.max(np.abs(probe.x - result.flows))) if probe.success else None
        maximum = case.solve(alternate=-objective)
        audit["maximum_feasible_reference_cost_cad"] = float(-maximum.objective)
        summary[scope] = {"reference": case.report(ref), "optimized": case.report(result.flows),
                          "alternative_references": alternatives, "validation": audit, "arcs": len(ref),
                          "pairs": int(case.arcs.route_id.nunique()), "sites": int(len(case.facilities)),
                          "isolated_sites": sorted(set(case.facilities.index) - set(case.arcs.origin) - set(case.arcs.destination)),
                          "sawmills": int((case.facilities.facility_type == "sawmill").sum())}
        if status:
            shadow = export[export.record.isin(("source", "receiver")) & (export.marginal.abs() > 1e-5)]
            summary[scope]["shadow_prices"] = shadow.sort_values("marginal").head(8).to_dict("records")
        table = case.arcs.assign(reference_odmt=ref, optimized_odmt=result.flows,
                                 difference_odmt=result.flows - ref, reference_class="entropy reconstruction",
                                 optimized_class="GAMS/CPLEX" if status else "SciPy/HiGHS")
        table["reference_cost_cad"] = table.reference_odmt * table.cost_cad_odmt
        table["optimized_cost_cad"] = table.optimized_odmt * table.cost_cad_odmt
        if status:
            table["reduced_cost"] = exported.loc[case.arcs.arc_id, "marginal"].to_numpy()
        table.to_csv(RESULTS / f"{label}-allocation.csv", index=False)
        margins = []
        for side, keys, maximums, used in (("source", case.source_keys, case.source, result.supply_used),
                                           ("destination", case.demand_keys, case.demand, result.demand_served)):
            reference_used = (case.lhs @ ref)[:len(keys)] if side == "source" else (case.lhs @ ref)[len(case.source):]
            for (site, fibre), cap, actual, previous in zip(keys, maximums, used, reference_used):
                margins.append({"side": side, "facility_id": site, "fibre": fibre, "maximum_odmt": cap,
                                "optimized_odmt": actual, "reference_odmt": previous, "unmatched_odmt": max(0, cap - actual)})
        pd.DataFrame(margins).to_csv(RESULTS / f"{label}-margins.csv", index=False)
        tables[scope] = (table, result, ref)

    table, optimal, baseline = tables["domestic"]
    domestic_target = domestic.solve().throughput
    closure = "bc483" if province == "BC" else "on3506"
    cases = [(f"Diesel {round((fuel - 1) * 100):+d}%", "freight", {"fuel": fuel}) for fuel in (0.75, 1.25, 1.50)]
    cases += [(f"Supply {round((supply - 1) * 100):+d}%", "supply", {"supply": supply}) for supply in (0.7, 0.8, 0.9, 1.1)]
    cases += [("Receiver closure", "disruption", {"closure": closure}),
              ("Low supply and demand", "uncertainty", {"supply": 0.8, "demand": 0.85, "fuel": 0.85, "payload_scale": 1.08}),
              ("High supply and demand", "uncertainty", {"supply": 1.2, "demand": 1.15, "fuel": 1.15, "payload_scale": 0.92})]
    cases += [(f"Carbon C${price}/t", "carbon", {"carbon": price}) for price in (0, 150, 500, 1500, 4000)]
    case_data = {}
    for name, family, kwargs in cases:
        case = factory(**kwargs)
        choice = case.solve()
        row = {"scenario": name, "family": family, **kwargs, **case.report(choice.flows)}
        if family in ("uncertainty", "freight"):
            row["baseline_cost"] = case.report(reconstruct(case, choice, DECAYS[province][1])[0])["cost"]
            row["scenario_savings_cad"] = row["baseline_cost"] - row["cost"]
        scenarios.append(row)
        if family == "disruption":
            case_data["closed_facility"] = closure
            case_data["closure_flows"] = choice.flows.tolist()
            write_include(case, f"{code}-closure.inc")
            if exe:
                export = run_gams(exe, "sensitivity_analysis", f"{code}-closure-gams", [f"--inputs=models/{code}-closure.inc"])
                comparison = export.loc[(export.record == "total") & (export.id == "physical_freight"), "level"].iloc[0]
                row["gams_highs_difference_cad"] = abs(comparison - row["cost"])
                assert row["gams_highs_difference_cad"] < 0.02
    for fraction in (0, 0.25, 0.5, 0.75, 1.0):
        if fraction == 1:
            # Every floor binds when their sum equals the fixed service target.
            report = domestic.report(baseline)
        else:
            choice = domestic.solve(lower=fraction * baseline, target=domestic_target)
            report = domestic.report(choice.flows)
        scenarios.append({"scenario": f"Retain {fraction:.0%}", "family": "contract", "retained": fraction,
                          "scenario_savings_cad": domestic.report(baseline)["cost"] - report["cost"], **report})
    write_include(domestic, f"{code}-contract50.inc", lower=0.5 * baseline)
    if exe:
        retention = run_gams(exe, "contract_constraints", f"{code}-contract50-gams", [f"--inputs=models/{code}-contract50.inc"])
        row = next(row for row in scenarios if row.get("retained") == 0.5)
        comparison = retention.loc[(retention.record == "total") & (retention.id == "physical_freight"), "level"].iloc[0]
        row["gams_highs_difference_cad"] = abs(comparison - row["cost"])
        assert row["gams_highs_difference_cad"] < 0.02
        mip = run_gams(exe, "mixed_integer_extension", f"{code}-integer",
                       [f"--inputs=models/{code}-domestic.inc", f"--target={optimal.throughput:.10f}"])
        mip = mip.set_index("arc")
        mip_flow = mip.loc[table.arc_id, "ODMT"].to_numpy()
        trips = mip.loc[table.arc_id, "trips"].to_numpy()
        mip_cost = float(mip.at["objective", "ODMT"])
        assert abs(mip_flow.sum() - optimal.throughput) < 0.01
        assert np.max(mip_flow - trips * table.payload_odmt.to_numpy()) < 0.01
        assert np.max(domestic.lhs @ mip_flow - domestic.rhs) < 0.01
        assert abs(mip_cost - trips @ (table.cost_cad_odmt * table.payload_odmt).to_numpy()) < 0.05
        summary["integer"] = {"cost": mip_cost, "trips": int(trips.sum()),
                              "bound": float(mip.at["objective_bound", "ODMT"]),
                              "status": int(mip.at["model_status", "ODMT"])}

    pd.DataFrame(scenarios).to_csv(RESULTS / f"{code}-sensitivity.csv", index=False)
    table = table.assign(disruption_odmt=case_data["closure_flows"])
    table.to_csv(RESULTS / f"{code}-domestic-allocation.csv", index=False)
    dataset = {
        "summary": summary, "scenarios": scenarios, "closed_facility": closure,
        "facilities": facilities[facilities.study_province == province].to_dict("records"),
        "domestic": table.to_dict("records"), "extended": tables["extended"][0].to_dict("records"),
    }
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gams", help="Absolute path to GAMS executable.")
    parser.add_argument("--highs-only", action="store_true", help="Generate a clearly labelled HiGHS-only run.")
    args = parser.parse_args()
    exe = None if args.highs_only else gams_executable(args.gams)
    if not exe and not args.highs_only:
        parser.error("GAMS executable missing; install the public runtime or explicitly pass --highs-only")
    facilities = pd.read_csv(DATA / "facilities.csv", keep_default_na=False)
    routes = pd.read_csv(ROOT / "data/routing/distance_matrix.csv")
    parameters = json.loads((DATA / "parameters.json").read_text())
    (DATA / "freight_parameters.json").write_text(json.dumps(FREIGHT, indent=2) + "\n")
    payload = {"solver": "GAMS / CPLEX with independent SciPy / HiGHS" if exe else "SciPy / HiGHS",
               "scipy": scipy.__version__, "executed_utc": datetime.now(timezone.utc).isoformat(),
               "parameters": parameters, "studies": {}}
    if exe:
        run_gams(exe, "introductory_transport", "introductory")
    for province in ("BC", "ON"):
        payload["studies"][province] = bundles(province, facilities, routes, parameters, exe)
        summary = payload["studies"][province]["summary"]["domestic"]
        print(f"{province}: {summary['sites']} sites, {summary['arcs']} grade arcs, "
              f"{summary['reference']['cost']:,.2f} CAD reference and {summary['optimized']['cost']:,.2f} CAD optimized",
              flush=True)
    validation = {p: {scope: result["summary"][scope]["validation"] for scope in ("domestic", "extended")}
                  for p, result in payload["studies"].items()}
    (RESULTS / "validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
    (RESULTS / "study.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
