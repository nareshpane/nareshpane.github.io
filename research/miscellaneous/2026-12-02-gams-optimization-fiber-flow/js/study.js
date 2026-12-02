import {$, $$, asset, esc, fmt, money, odmt, pct, provinces, table} from "./common.js";
import {atlas} from "./maps.js";
import {balance, carbonPlot, cascade, contractPlot, distributions, flowAnalysis, matrixDemo, sensitivityPlot, waterfall} from "./charts.js";

const getJSON = async path => {
  const response = await fetch(asset(path));
  if (!response.ok) throw new Error(path + " returned " + response.status);
  return response.json();
};
const codeFiles = {
  "gams-code": {
    "models/introductory_transport.gms": "A balanced two-by-two LP with a known C$415 optimum. CPLEX verifies the shipment quantities and objective value.",
    "models/fibre_transport_core.gms": "Shared sparse LP with origin–grade and destination–grade constraints and caps on grade-specific arcs. Two lexicographic CPLEX solves yield shipments, the objective value, marginals and reduced costs for CSV export.",
    "models/british_columbia.gms": "Loads B.C.’s domestic margins, admissible links and freight coefficients for the shared two-stage LP.",
    "models/ontario.gms": "Loads Ontario’s domestic margins, admissible links and freight coefficients for the shared two-stage LP.",
    "models/cross_border.gms": "Applies the same LP to an extended network with capped external demand and scenario-specific freight coefficients.",
    "models/contract_constraints.gms": "Loads the shipment retention floors from a scenario include. CPLEX optimizes at maximum feasible throughput subject to those floors and capacity limits.",
    "models/sensitivity_analysis.gms": "Applies the core model to revised demand or freight parameters. Either provincial closure include reproduces its corresponding disruption case.",
    "models/mixed_integer_extension.gms": "The CPLEX mixed-integer solve chooses whole trip counts and continuous shipment quantities at the established throughput, then exports the bound and trip counts.",
  },
  "python-code": {
    "scripts/download_data.py": "Retrieves public inventories, statistics and boundaries and records their file hashes in a dated manifest.",
    "scripts/prepare_facilities.py": "Standardizes published coordinates, verifies provincial assignments and estimates dry margins with explicit evidence and assumption tags.",
    "scripts/build_routes.py": "Obtains or reuses Valhalla routes for both truck legs, validates lengths and endpoints and caches the derived spatial data.",
    "scripts/construct_baseline.py": "Fits the gravity prior by iterative proportional fitting on supported cells of the augmented transport matrix.",
    "scripts/solve_study.py": "Generates GAMS includes, runs CPLEX, checks the objectives against independently indexed HiGHS models and evaluates sensitivity to assumptions.",
    "scripts/generate_web_assets.py": "Projects and simplifies geometries for browser rendering and exports the source catalogue.",
  },
};

function scrollToPageAnchor(behavior = "auto") {
  document.getElementById(location.hash.slice(1))?.scrollIntoView({block: "start", behavior});
}

function navigation() {
  const content = $("#contents");
  const compact = matchMedia("(max-width: 790px)");
  const nav = $("#toc");
  const sections = $$("main > section");
  nav.replaceChildren();
  content.open = !compact.matches;
  compact.addEventListener("change", ev => { content.open = !ev.matches; });
  const anchor = (id, title) => {
    const a = document.createElement("a");
    a.href = "#" + id;
    a.textContent = title;
    a.addEventListener("click", () => { if (compact.matches) content.open = false; });
    return a;
  };
  const entries = [];
  for (const sec of sections) {
    const group = document.createElement("div");
    group.className = "toc-group";
    const firstHeading = $("h2",sec).textContent;
    const label = firstHeading.match(/^\d+\./)?.[0];
    const head = anchor(sec.id, (label ? label + " " : "") + sec.dataset.nav);
    const list = document.createElement("div");
    list.className = "subnav";
    list.hidden = true;
    entries.push({el:sec, a:head, head, list});
    for (const heading of $$("h3[id]",sec)) {
      const a = anchor(heading.id, heading.textContent);
      list.append(a);
      entries.push({el:heading,a,head,list});
    }
    group.append(head);
    if (list.childElementCount) group.append(list);
    nav.append(group);
  }
  let previous = null;
  let ticking = false;
  function track() {
    ticking = false;
    const margin = compact.matches ? 115 : 145;
    const entry = entries.findLast(e => e.el.getBoundingClientRect().top < margin);
    if (previous === entry) return;
    if (previous) {
      previous.a.removeAttribute("aria-current");
      previous.head.removeAttribute("aria-current");
      previous.list.hidden = true;
    }
    if (entry) {
      entry.list.hidden = !entry.list.children.length;
      entry.head.setAttribute("aria-current", "true");
      if (entry.a !== entry.head) entry.a.setAttribute("aria-current", "location");
      if (content.open && !compact.matches) {
        const sidebar = $(".sidebar");
        const {top,bottom} = entry.a.getBoundingClientRect();
        if (top < 18 || bottom > innerHeight - 18) sidebar.scrollTop += top - innerHeight * .42;
      }
    }
    previous = entry;
  }
  const requestTrack = () => {
    if (!ticking) { ticking = true; requestAnimationFrame(track); }
  };
  addEventListener("scroll", requestTrack, {passive:true});
  addEventListener("resize", requestTrack);
  addEventListener("hashchange", () => {
    scrollToPageAnchor();
    requestTrack();
  });
  track();
  return requestTrack;
}

function highlight(code, path) {
  const python = path.endsWith(".py");
  const pattern = python ? /("""[\s\S]*?"""|#[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:def|import|from|if|elif|else|class|return|for|while|in|with|as|raise|assert|try|except|None|True|False)\b)/gim :
    /(^\*[^\n]*|^\$[^\n]*|'[^'\n]*'|"[^"\n]*"|\b(?:positive|sets?|parameters?|variables?|equations?|model|solve|using|minimizing|maximizing|display|option|abort|loop|put|putclose|scalar|integer|file|sum)\b)/gim;
  let start = 0;
  let result = "";
  for (const match of code.matchAll(pattern)) {
    const word = match[0];
    const css = /^[*#]/.test(word) ? "code-comment" : /^["']/.test(word) ? "code-string" : "code-key";
    result += esc(code.slice(start,match.index)) + '<span class="' + css + '">' + esc(word) + '</span>';
    start = match.index + word.length;
  }
  return result + esc(code.slice(start));
}

function codeListings() {
  for (const [id, files] of Object.entries(codeFiles)) {
    const host = $("#" + id);
    for (const [path, note] of Object.entries(files)) {
      const panel = document.createElement("details");
      panel.className = "code-panel";
      panel.innerHTML = '<summary><code>' + esc(path.split("/").at(-1)) + '</code></summary><div class="code-inner"><p>' + esc(note) +
        '</p><div class="segmented"><a href="' + asset(path) + '" download>Download source</a><button type="button">Copy code</button></div>' +
        '<pre tabindex="0"><code></code></pre></div>';
      const code = $("pre code",panel);
      const copy = $("button",panel);
      let text;
      let pending;
      async function load() {
        if (text !== undefined) return text;
        pending ??= fetch(asset(path)).then(response => {
          if (!response.ok) throw new Error("Source returned " + response.status);
          return response.text();
        });
        text = await pending;
        return text;
      }
      panel.addEventListener("toggle", async () => {
        if (!panel.open) return;
        try {
          code.innerHTML = highlight(await load(),path);
        } catch {
          code.textContent = "The source could not be loaded. Try the direct download.";
          pending = undefined;
        }
      });
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(await load());
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Select the source to copy";
        }
      });
      host.append(panel);
    }
  }
}

function references(items) {
  const links = Object.fromEntries(items.map(r => [r.source_id,r.source_url]));
  $$("[data-cite]").forEach(a => { if (links[a.dataset.cite]) a.href = links[a.dataset.cite]; });
  $("#reference-list").innerHTML = items.map(r => "<li>" + esc(r.publisher) + ". " +
    (r.publication_date ? esc(r.publication_date) + ". " : "") + '<a href="' + esc(r.source_url) + '">' + esc(r.source_title) +
    "</a>. <span class=\"figure-note\">" + esc(r.limitations) + ".</span></li>").join("");
  return links;
}

function downloads() {
  const files = {
    "README.md":"Methods, licences and run instructions", "run_pipeline.ps1":"PowerShell pipeline", "requirements.txt":"Python dependencies",
    "sources.csv":"Source manifest", "data_dictionary.csv":"Data dictionary",
    "data/processed/facilities.csv":"Modelled facilities and annual dry margins", "data/processed/roster.csv":"Selected operating roster",
    "data/spatial/published_inventory.geojson":"Published B.C. and Ontario inventory", "data/spatial/facilities.geojson":"Study facilities GeoJSON",
    "data/spatial/routes.geojson":"Simplified truck paths GeoJSON", "data/routing/route_cache.json.gz":"Full routed geometry cache",
    "data/routing/distance_matrix.csv":"Road matrix and route eligibility", "data/processed/annual_anchors.csv":"Published annual input aggregates",
    "data/processed/monthly_anchors.csv":"Published monthly inputs and flags", "data/processed/freight_parameters.json":"Assumed freight parameters",
    "data/processed/parameters.json":"Calibration parameters", "results/study.json":"Full machine-readable study results",
    "results/validation.json":"Computational validation", "results/introductory.lst":"GAMS example listing",
  };
  for (const province of Object.keys(provinces)) {
    const code = province.toLowerCase();
    Object.assign(files, {
      ["results/" + code + "-domestic-allocation.csv"]:province + " grade arcs, costs and both allocations",
      ["results/" + code + "-extended-allocation.csv"]:province + " extended allocation",
      ["results/" + code + "-domestic-margins.csv"]:province + " supply and demand fulfilment",
      ["results/" + code + "-sensitivity.csv"]:province + " sensitivity results",
      ["results/" + code + "-domestic-gams.csv"]:province + " GAMS marginals and output",
      ["results/" + code + "-domestic-gams.lst"]:province + " GAMS listing",
      ["results/" + code + "-domestic-gams.log"]:province + " GAMS solve log",
      ["models/" + code + "-domestic.inc"]:province + " GAMS input include",
      ["models/" + code + "-extended.inc"]:province + " GAMS extended input include",
      ["models/" + code + "-closure.inc"]:province + " GAMS disruption input include",
      ["models/" + code + "-contract50.inc"]:province + " GAMS 50% retention input include",
      ["results/" + code + "-integer.csv"]:province + " GAMS integer trips",
    });
  }
  $("#download-list").innerHTML = Object.entries(files).map(([path,label]) =>
    '<a href="' + asset(path) + '" download>' + esc(label) + "</a>").join("");
}

function results(study, parameters, province) {
  const code = province.toLowerCase();
  const {reference:r, optimized:o, pairs, arcs, sites, sawmills, isolated_sites:isolated} = study.summary.domestic;
  const ext = study.summary.extended;
  const closed = study.facilities.find(f => f.facility_id === study.closed_facility);
  const loss = study.scenarios.find(s => s.family === "disruption");
  const list = [
    ["Estimated external residue supply",odmt(r.supply),odmt(o.supply)],
    ["Contestable receiver demand",odmt(r.demand),odmt(o.demand)],
    ["Delivered / demand fulfilled",odmt(r.allocated),odmt(o.allocated)],
    ["Unused residue",odmt(r.unused),odmt(o.unused)],
    ["Unmet downstream demand",odmt(r.unmet),odmt(o.unmet)],
    ["Transportation expenditure",money(r.cost,2),money(o.cost,2)],
    ["Annual loaded intensity",fmt(r.tonne_km/1e6,1)+"M ODMT-km",fmt(o.tonne_km/1e6,1)+"M ODMT-km"],
    ["Shipment-weighted loaded haul",fmt(r.haul,1)+" km",fmt(o.haul,1)+" km"],
    ["Truck equivalents",fmt(r.truckloads),fmt(o.truckloads)],
    ["Loaded + return vehicle-km",fmt(r.vehicle_km/1e6,2)+"M km",fmt(o.vehicle_km/1e6,2)+"M km"],
    ["Estimated tailpipe combustion",fmt(r.emissions)+" t CO₂",fmt(o.emissions)+" t CO₂"],
    ["Active physical connections",fmt(r.links),fmt(o.links)],
  ];
  const host = $("#" + code + "-results");
  host.innerHTML = '<div class="panel green"><strong>' + money(r.cost-o.cost,2) + ' in conditional annual freight savings</strong><p>' +
    pct(1-o.cost/r.cost) + ' of reconstructed freight expenditure at ' + odmt(o.allocated) + ' delivered. ' + sawmills + ' sawmills, ' + (sites-sawmills) +
    ' downstream sites, ' + pairs + ' routed facility pairs and ' + arcs + ' grade-specific arcs.' + (isolated.length ?
    ' Facilities without an eligible link include ' + esc(isolated.map(id => study.facilities.find(f => f.facility_id === id).facility_name).join(", ")) + "." : "") +
    '</p><div class="waterfall"></div></div>' + table(["Annual measure","Reconstructed","Optimized"],list);
  waterfall($(".waterfall",host),r.cost,o.cost);
  $("#" + code + "-external-results").innerHTML = table(["Measure","Domestic","Extended scenario"],[
    ["Grade-specific arcs",arcs,ext.arcs],
    ["External potential receiver demand",odmt(0),odmt(ext.optimized.demand-o.demand)],
    ["External deliveries, optimized",odmt(0),odmt(ext.optimized.external)],
    ["Total delivered",odmt(o.allocated),odmt(ext.optimized.allocated)],
    ["Reference freight",money(r.cost,2),money(ext.reference.cost,2)],
    ["Optimized freight",money(o.cost,2),money(ext.optimized.cost,2)],
  ]) + '<p class="figure-note">The extended case minimizes freight at its own maximum feasible throughput. The freight difference therefore includes the effect of any additional deliveries.</p>';
  $("#" + code + "-closure").innerHTML = '<div class="panel violet"><strong>Removal of ' + esc(closed.facility_name) +
    ' annual intake</strong><p>Relative to the central optimum, annual deliveries change from ' + odmt(o.allocated) + ' to ' + odmt(loss.allocated) +
    '. Unused supply shifts from ' + odmt(o.unused) + ' to ' + odmt(loss.unused) + '. Freight expenditure in the disruption case is ' +
    money(loss.cost,2) + '.</p></div>';
  $("#" + code + "-anchor").textContent = province === "BC" ?
    "Estimated external supply in the selected catchments totals " + odmt(r.supply) + " of chips, fines and bark. " +
    "The public 2025 B.C. Interior series reports " + odmt(parameters.chips_kodmt["British Columbia interior"]*1000) +
    " of softwood chip production and " + odmt(parameters.chips_shipments_kodmt["British Columbia interior"]*1000) +
    " of shipments, including deliveries outside the study catchments. Relative to " +
    fmt(parameters.lumber_km3["British Columbia interior"]*1000) + " m³ of reported softwood lumber, chip production corresponds to " +
    fmt(parameters.chip_per_lumber_m3.Interior,3) + " ODMT per m³." +
    (parameters.chips_december_stock_kodmt?.["British Columbia interior"] != null ? " Reported December stocks were " +
    odmt(parameters.chips_december_stock_kodmt["British Columbia interior"]*1000) + "." : " December stock tonnage was suppressed.") :
    "Ontario’s supply estimates draw on disclosures at company and site level. GreenFirst reported " +
    fmt(parameters.ontario_corporate_anchors.greenfirst_actual_mmfbm,1) +
    " million board feet of 2025 lumber output across four Ontario mills. The study apportions the total in proportion " +
    "to reported mill capacities. Estimates for the remaining sawmills combine site or corporate disclosures with assumed utilisation.";
  const chart = $("#" + code + "-flow-analysis");
  flowAnalysis(chart,study);
  const reallocations = study.domestic.toSorted((a,b) => Math.abs(b.difference_odmt) - Math.abs(a.difference_odmt)).slice(0,4);
  const names = Object.fromEntries(study.facilities.map(f => [f.facility_id,f.facility_name]));
  chart.insertAdjacentHTML("beforeend", "<details class=\"panel green\"><summary>Largest changes on grade-specific routes</summary>" +
    table(["Origin → destination","Grade","Reconstructed","Optimized","Change"], reallocations.map(a => [
      names[a.origin]+" → "+names[a.destination],a.fibre,odmt(a.reference_odmt),odmt(a.optimized_odmt),odmt(a.difference_odmt)
    ])) + "</details>");
  return {r,o,saved:r.cost-o.cost,rates:pct(1-o.cost/r.cost)};
}

function comparative(data, summary) {
  const outcomes = Object.entries(summary);
  $("#hero-results").innerHTML = outcomes.map(([p,s]) =>
    '<a class="hero-result" href="#' + (p === "BC" ? "british-columbia" : "ontario") + '"><strong>' + provinces[p] +
    '</strong><b>' + s.rates + '</b><small>Conditional freight savings · 2025 sample</small></a>').join("");
  $("#dashboard").innerHTML = outcomes.map(([p,{r,o,saved}]) => {
    const d = data[p].summary.domestic;
    return '<div class="panel green"><strong>' + provinces[p] + '</strong>' + table(["Metric","Annual domestic model"],[
      ["Sawmills / downstream facilities",d.sawmills+" / "+(d.sites-d.sawmills)],["Contestable supply",odmt(o.supply)],
      ["Allocated",odmt(o.allocated)],["Reference → optimized freight",money(r.cost,2)+" → "+money(o.cost,2)],
      ["Conditional savings",money(saved,2)+" · "+pct(saved/r.cost)],
      ["Shipment-weighted loaded haul",fmt(r.haul,1)+" → "+fmt(o.haul,1)+" km"],["Reduction in transport intensity",pct(1-o.tonne_km/r.tonne_km)],
      ["Savings per delivered ODMT","C$"+fmt(saved/o.allocated,2)],
      ["Tailpipe emissions change",fmt(o.emissions-r.emissions)+" t CO₂"],
    ]) + '</div>';
  }).join("");
  $("#conclusion-results").innerHTML = '<p><strong>' + money(summary.BC.saved,2) + ' in B.C. and ' + money(summary.ON.saved,2) +
    ' in Ontario</strong> are the estimated annual freight savings relative to the central reconstructions. ' +
    'Shipment-weighted loaded hauls fall by ' + fmt(summary.BC.r.haul-summary.BC.o.haul,1) + ' km in B.C. and ' + fmt(summary.ON.r.haul-summary.ON.o.haul,1) +
    ' km in Ontario at constant aggregate deliveries. Both comparisons depend on the priors and modelled margins.</p>';
  $("#uncertainty-table").innerHTML = table(["Province","Savings across priors","Joint low / high cases","Feasible freight envelope"],outcomes.map(([p,{o}]) => {
    const study = data[p];
    const a = Object.values(study.summary.domestic.alternative_references).map(x => x.cost-o.cost);
    const b = study.scenarios.filter(s => s.family === "uncertainty").map(s => s.scenario_savings_cad);
    return [provinces[p],money(Math.min(...a),2)+"–"+money(Math.max(...a),2),b.map(n=>money(n,2)).join(" / "),
      money(o.cost,2)+"–"+money(study.summary.domestic.validation.maximum_feasible_reference_cost_cad,2)];
  }));
  $("#mip-results").innerHTML = table(["Province","Whole-truck loads","Feasible freight / lower bound","GAMS model status"],
    outcomes.map(([p]) => { const m = data[p].summary.integer; return m ?
      [provinces[p],fmt(m.trips),money(m.cost,4)+" / "+money(m.bound,4),m.status === 1 ? "Optimal" : "Integer solution within configured gap"] :
      [provinces[p],"—","—","GAMS runtime unavailable"]; }));
  $("#validation-table").innerHTML = table(["Case","GAMS / HiGHS objective difference","Max. flow violation","Reference fit residual","LP status"],
    Object.entries(data).flatMap(([p,d]) => ["domestic","extended"].map(k => {
      const q = d.summary[k].validation;
      return [p+" "+k,q.gams_highs_difference_cad == null ? "—" : "C$"+q.gams_highs_difference_cad.toExponential(2),
        Math.max(q.source_violation_odmt,q.demand_violation_odmt,q.bound_violation_odmt).toExponential(2)+" ODMT",
        q.entropy_balance_residual_odmt.toExponential(2)+" ODMT",q.solver_status.model === 1 ? "Optimal in both" : "HiGHS optimal"];
    })));
  const prices = Object.entries(data).flatMap(([p,d]) => (d.summary.domestic.shadow_prices ?? []).map(x => {
    const site = d.facilities.find(f => f.facility_id === x.id);
    return [site?.facility_name ?? x.id,p + " · " + x.record,x.fibre,"C$" + fmt(x.marginal,2)];
  }));
  $("#shadow-prices").innerHTML = prices.length ? table(["Facility","Capacity row","Grade","CAD per extra ODMT"],prices) +
    '<p class="figure-note">The table reports the most negative capacity-row marginals at the solver’s exported basis. The GAMS CSVs contain arc-bound marginals and the remaining rows.</p>' :
    '<p class="figure-note">See the GAMS exports for row and arc-bound marginals.</p>';
  const scenarios = Object.entries(data).flatMap(([p,d]) => d.scenarios.filter(x => ["freight","supply","disruption"].includes(x.family))
    .map(x => [p+" · "+x.scenario,odmt(x.allocated),money(x.cost,2),fmt(x.haul,1)+" km",fmt(x.emissions)+" t CO₂"]));
  $("#scenario-table").innerHTML = table(["Province and stress test","Delivered","Freight","Loaded haul","Tailpipe CO₂"],scenarios);
  distributions($("#distribution"),data);
  contractPlot($("#contracts"),data);
  carbonPlot($("#carbon-chart"),data);
  sensitivityPlot($("#sensitivity-chart"),data);
}

const refreshTOC = navigation();
codeListings();
downloads();
cascade();
balance();
matrixDemo();
if (window.renderMathInElement) window.renderMathInElement(document.querySelector("main"), {throwOnError:false, delimiters:[
  {left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false}
]});
try {
  const [study, web] = await Promise.all([getJSON("results/study.json"),getJSON("results/web-data.json")]);
  const links = references(web.sources);
  const summary = {};
  for (const [province, dataset] of Object.entries(study.studies)) {
    atlas($('[data-atlas="' + province + '"]'),province,dataset,web.maps[province],links);
    summary[province] = results(dataset,study.parameters,province);
  }
  comparative(study.studies,summary);
  if (location.hash) {
    // Figures and math fonts can shift a fragment after the initial browser jump.
    const initialHash = location.hash;
    await document.fonts.ready;
    if (location.hash === initialHash) scrollToPageAnchor("instant");
  }
  refreshTOC();
} catch (error) {
  $("#hero-results").innerHTML = '<p class="text-error">Study data could not load. Serve this directory over HTTP or open the page through GitHub Pages.</p>';
  console.error(error);
}
