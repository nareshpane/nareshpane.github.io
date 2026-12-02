# Forest Fibre Flow Optimization Using GAMS

The study models selected 2025 industrial catchments in British Columbia and Ontario. The headline comparison holds feasible service, commodities, capacities, costs and route eligibility fixed. The reference is an entropy fit and the optimized allocation is the GAMS/CPLEX result. Savings are model-based differences from the fit. The selected catchments and uncertain margins preclude provincial extrapolation.

## Reproduce on Windows

From the asset directory, install `requirements.txt` into a Python environment. The public GAMS runtime provides a size-limited demonstration licence. If a licensed GAMS executable is already available, use `-Gams` and install the Python dependencies separately. The study uses CPLEX.

```powershell
python -m pip install -r requirements.txt
.\run_pipeline.ps1
Set-Location ..
python -m http.server 8765 --bind 127.0.0.1
```

Open [the preview](http://127.0.0.1:8765/2026-12-02-gams-optimization-fiber-flow.html). The default pipeline uses the checked-in snapshot offline. `-Download` acquires missing public inputs and `-FetchRoutes` requests missing candidate routes. For a new snapshot, remove old acquisition copies in a separate run directory first. Cache reuse preserves the earlier routing date when coordinates match. `-HighsOnly` solves the central model with HiGHS and records provenance in `study.json`. Use a fresh copy to avoid mixing old GAMS outputs with a HiGHS-only run.

## Individual GAMS runs

```powershell
gams models/introductory_transport.gms lo=3 o=results/introductory.lst
gams models/british_columbia.gms lo=3 o=results/bc-domestic-gams.lst
gams models/ontario.gms lo=3 o=results/on-domestic-gams.lst
gams models/cross_border.gms --inputs=models/on-extended.inc --output=results/on-extended-gams.csv
gams models/contract_constraints.gms --inputs=models/bc-contract50.inc --output=results/bc-contract50-gams.csv
```

The generated `*.inc` files preserve precision for the solver. The gzip route cache retains both road geometries per pair. `routes.geojson` provides a lighter display copy. Routes use December 2026 conditions and check tagged access. Ontario’s 2026 roadmap and B.C.’s Northwood closure announcement contextualize the historical case.

## Interpretation

- The first LP maximizes feasible service. The second minimizes freight while fixing the first pass’s service total. Unused supply and unmet demand are the residuals of the included network.
- Dummy cells in IPF reconcile unmatched margins. The reference allocation and cost optimum have equal throughput. The extended market and shutdown cases can change throughput and should be interpreted at their own levels of service.
- B.C. Interior chip generation uses the 12 complete months in Statistics Canada’s chip and lumber cubes. The coastal conversion is a scenario transfer. GreenFirst’s observed Ontario group production and the Domtar Northwestern capacity total inform Ontario estimates. Individual allocations and missing provincial aggregates remain uncertain. Ontario’s chip programme reports green tonnes for a fiscal period.
- The public Harmac approach ends near Wave Place. The private last leg is excluded. A narrow inland strip along the Canadian side of the 49th parallel reduces misclassification by generalized cartography.
- Hinton and International Falls are bounded external market options. Extra freight charges and lower payloads apply. The scenario excludes external inbound supply. Historical trade and sourcing information do not confirm the available capacity or any current bilateral route volumes.
- Freight rates, moisture, density, pulping yield, unreported utilisation and external fibre shares are engineering or scenario assumptions. Carbon covers direct diesel combustion for loaded and return travel. The integer annual trip case leaves dispatch and vehicle scheduling open.
- The executed scenarios vary fuel, supply, receiver capacity, contracts, joint input uncertainty and carbon values. The article also describes prospective robust, stochastic and multiperiod formulations.

## Sources and permissions

`sources.csv` records primary evidence and limitations. `data/raw/retrieval.json` stores official acquisition URLs and SHA-256 checksums. Public B.C. and Ontario inventory releases carry their Open Government Licences. Statistics Canada data use the Statistics Canada Open Licence. Natural Earth cartography is public domain. Road data are derived from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL attribution and share-alike. FOSSGIS provides the public Valhalla instance. The pinned KaTeX release is bundled under its licence in `vendor/katex`.

## Verification

Run `python tests/validate_outputs.py` for static and numerical checks. With the preview server running, run `python tests/browser_check.py --browser path/to/chrome.exe --screenshots path/to/folder` to check responsive layout, map controls, interpolation, charts, source display, downloads, clipboard and navigation.
