import { $, $$, esc, fmt, money, odmt, fibres, provinces, colors, svg } from "./common.js";

const views = [
  ["geo", "Industrial geography", "Published facility locations and their roles in the model."],
  ["volume", "Supply and demand", "Marker area represents estimated supply or demand open to external procurement for the selected grade."],
  ["road", "Truck accessibility", "Recommended truck paths for the loaded leg, drawn from the route cache."],
  ["reference", "Reference allocation", "Shipments reconstructed by fitting a spatial prior to the supply and demand margins."],
  ["optimal", "Optimized allocation", "Minimum freight expenditure at the maximum feasible throughput, as solved in GAMS."],
  ["delta", "Spatial redistribution", "Increases and decreases in annual tonnage by route relative to the reconstructed reference."],
  ["savings", "Regional savings", "Freight differences attributed to the region of origin at equal aggregate throughput."],
  ["closure", "Receiver disruption", "Modelled shipments after removing the receiver’s full annual intake margin."],
  ["compare", "Compare reference and optimized", "Pan or zoom either map to compare at a common scale."],
  ["transition", "Explore the reallocation", "The slider blends the two allocations under their common linear constraints."],
];
const types = {sawmill: "Sawmill", pulp: "Pulp / paper", pellet: "Pellet", panel: "Panel", bioenergy: "Bioenergy"};
const fill = {sawmill: "#285840", pulp: "#4d6e95", pellet: "#9a5c32", panel: "#735588", bioenergy: "#b37929"};
const shape = {sawmill: '<circle r="4.8"/>', pulp: '<rect x="-4.5" y="-4.5" width="9" height="9" rx="1"/>',
  pellet: '<path d="M0,-6 L5.5,4.5 L-5.5,4.5Z"/>', panel: '<path d="M0,-6L6,0L0,6L-6,0Z"/>',
  bioenergy: '<path d="M-4,-5H4L6,0 4,5H-4L-6,0Z"/>'};
const gradeOrder = {chips: 0, fines: 1, bark: 2};
const routeWidth = quantity => .7 + 4.7 * Math.sqrt(Math.abs(quantity) / 200000);
const swatch = (color, grade = "", width = 3.2, dash = "") => '<svg class="route-swatch" viewBox="0 0 42 12" aria-hidden="true">' +
  '<path class="' + grade + '" d="M2,6H40" stroke="' + color + '" stroke-width="' + width + '" stroke-linecap="round"' +
  (dash ? ' stroke-dasharray="' + dash + '"' : "") + '/></svg>';
const option = (key, label) => '<option value="' + esc(key) + '">' + esc(label) + '</option>';
const dropdown = (name, choices, title) => '<label>' + title + '<select data-field="' + name + '">' +
  choices.map(([k, v]) => option(k, v)).join("") + '</select></label>';

function makePane(container, map, label) {
  const pane = document.createElement("div");
  pane.className = "map-pane";
  const heading = document.createElement("strong");
  heading.className = "map-label";
  heading.textContent = label;
  const canvas = svg("svg", {class: "map-svg", viewBox: "0 0 560 370", role: "group", "aria-label": label + " map", tabindex: 0});
  const world = svg("g");
  const base = svg("g");
  for (const b of map.bounds) base.append(svg("path", {class: "boundary" + (b.focus ? " focal-boundary" : ""), d: b.path}));
  const paths = svg("g");
  const highlight = svg("g", {class: "route-selection", "aria-hidden": "true"});
  const sites = svg("g");
  const text = svg("g");
  for (const place of map.labels) {
    const labelText = svg("text", {class: place.region ? "region-label" : "place", "text-anchor": place.dx < 0 ? "end" : "start"});
    labelText.textContent = place.label;
    text.append(labelText);
  }
  const scale = svg("g");
  const line = svg("path", {stroke: "#4b6050", fill: "none", "stroke-width": 1.2});
  const distance = svg("text", {class: "scale", y: 334});
  scale.append(line, distance);
  world.append(base, paths, highlight);
  canvas.append(world, text, sites, scale);
  pane.append(heading, canvas);
  container.append(pane);
  return {pane, canvas, world, paths, highlight, sites, text, line, distance, routes: new Map()};
}

export function atlas(container, province, study, map, sourceLinks) {
  const facilityById = Object.fromEntries(study.facilities.map(f => [f.facility_id, f]));
  const list = key => [...new Set(study.facilities.map(f => f[key]))].sort().map(v => [v, v]);
  const all = ["*", "All"];
  container.innerHTML = '<strong class="map-title">' + provinces[province] + ' fibre atlas</strong>' +
    '<p class="figure-note" data-summary></p><div class="atlas-controls">' +
    dropdown("view", views.map(([key,label], i) => [key, i < 8 ? province + "-" + (i + 1) + " · " + label : label]), "Map view") +
    dropdown("region", [all, ...list("region")], "Region") +
    dropdown("company", [all, ...list("company_name")], "Company") +
    dropdown("facility", [all, ...Object.entries(types)], "Facility kind") +
    dropdown("fibre", [all, ...Object.entries(fibres)], "Fibre") +
    dropdown("scope", [["domestic","Domestic"],["extended","Extended network"],["external","External links only"]], "Geographic scope") +
    dropdown("min", [[0,"All positive flows"],[1000,"≥ 1,000 ODMT"],[10000,"≥ 10,000 ODMT"],[25000,"≥ 25,000 ODMT"]], "Shipment size") +
    '</div><div class="map-tools"><div class="segmented" aria-label="Map zoom">' +
    '<button type="button" data-pan="+" aria-label="Zoom in">+</button><button type="button" data-pan="-" aria-label="Zoom out">−</button>' +
    '<button type="button" data-pan="reset">Reset map</button></div>' +
    '<label data-slide>Reference <input type="range" min="0" max="100" value="0" aria-label="Allocation interpolation"> Optimized</label><output data-total></output></div>' +
    '<div class="map-columns"></div><div class="legend"></div>' +
    '<div class="map-inspector" tabindex="0" aria-live="polite"><p>Select a mill or route to view quantities and sources.</p></div>' +
    '<p class="figure-note">© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a> (ODbL), Valhalla / FOSSGIS and Natural Earth. ' +
    map.projection + '. Route lines follow cached road geometry. Drag or use arrow keys to pan. Select a route to hold its highlight.</p>';
  const field = key => $('[data-field="' + key + '"]', container);
  const inspector = $(".map-inspector", container);
  const columns = $(".map-columns", container);
  const slider = $("[data-slide] input", container);
  const camera = {x: 0, y: 0, z: 1};
  const button = (txt, text) => '<span>' + txt + " " + text + '</span>';
  const refLink = id => id in sourceLinks ? '<a href="' + esc(sourceLinks[id]) + '">' + esc(id) + '</a>' : "";
  field("view").value = "compare";
  let panes = [];
  let lastModes = "";
  let pinnedRoute = null;
  let pinnedPane = null;

  function reposition() {
    for (const pane of panes) {
      pane.world.setAttribute("transform", "translate(" + camera.x + " " + camera.y + ") scale(" + camera.z + ")");
      [...pane.text.children].forEach((label, i) => {
        const d = map.labels[i];
        label.setAttribute("x", d.position[0] * camera.z + camera.x + d.dx);
        label.setAttribute("y", d.position[1] * camera.z + camera.y + d.dy);
      });
      for (const item of pane.sites.children) {
        const [x, y] = map.sites[item.dataset.id];
        item.setAttribute("transform", "translate(" + (x * camera.z + camera.x) + " " + (y * camera.z + camera.y) + ")");
      }
      const km = camera.z > 2.15 ? 50 : 100;
      const length = map.km100 * camera.z * km / 100;
      pane.line.setAttribute("d", "M16,339v6h" + length + "v-6");
      pane.distance.setAttribute("x", 16 + length / 2);
      pane.distance.textContent = km + " km";
    }
  }

  function zoom(factor) {
    const next = Math.min(4, Math.max(.85, camera.z * factor));
    camera.x = 280 - (280 - camera.x) * next / camera.z;
    camera.y = 185 - (185 - camera.y) * next / camera.z;
    camera.z = next;
    reposition();
  }

  function wire(pane) {
    let drag = null;
    pane.canvas.addEventListener("pointerdown", event => {
      if (event.target.closest(".map-site,.route-focus")) return;
      pane.canvas.setPointerCapture(event.pointerId);
      drag = [event.clientX, event.clientY, camera.x, camera.y];
    });
    pane.canvas.addEventListener("pointermove", event => {
      if (!drag) return;
      const px = 560 / pane.canvas.getBoundingClientRect().width;
      camera.x = drag[2] + (event.clientX - drag[0]) * px;
      camera.y = drag[3] + (event.clientY - drag[1]) * px;
      reposition();
    });
    pane.canvas.addEventListener("lostpointercapture", () => drag = null);
    pane.canvas.addEventListener("keydown", event => {
      if (event.key === "Escape" && pinnedRoute) {
        pinnedRoute = pinnedPane = null;
        showRoute();
        inspector.innerHTML = "<p>Select a mill or route to view quantities and sources.</p>";
        pane.canvas.focus({preventScroll: true});
        return;
      }
      if (event.target !== pane.canvas) return;
      const directions = {ArrowUp: [0, 22], ArrowDown: [0,-22], ArrowLeft:[22,0], ArrowRight:[-22,0]};
      if (event.key in directions) {
        event.preventDefault();
        camera.x += directions[event.key][0];
        camera.y += directions[event.key][1];
        reposition();
      }
    });
  }

  function showRoute(preview) {
    for (const pane of panes) {
      pane.highlight.replaceChildren();
      const route = pane.routes.get(preview ?? pinnedRoute);
      if (route) {
        // This layer follows the same path and sits above all overlapping routes.
        const width = Number(route.attributes["stroke-width"]);
        pane.highlight.append(
          svg("path", {class: "flow flow-casing", d: route.attributes.d, stroke: "#fffcf2", "stroke-width": width + 3.6}),
          svg("path", {...route.attributes, "stroke-opacity": 1, "stroke-width": width + 1.15}),
        );
      }
      for (const [id, item] of pane.routes) item.element.setAttribute("aria-pressed", id === pinnedRoute);
    }
  }

  function restorePinned() {
    showRoute();
    const route = pinnedPane?.routes.get(pinnedRoute) ?? panes.find(pane => pane.routes.has(pinnedRoute))?.routes.get(pinnedRoute);
    if (route) inspector.innerHTML = route.description;
  }

  function inspect(element, description, plain, route) {
    element.setAttribute("tabindex", 0);
    element.setAttribute("role", "button");
    element.setAttribute("aria-label", plain);
    const show = () => {
      inspector.innerHTML = description;
      if (route) showRoute(route.id);
    };
    const select = () => {
      if (route) {
        pinnedRoute = route.id;
        pinnedPane = route.pane;
      }
      show();
    };
    element.addEventListener("focus", show);
    element.addEventListener("pointerenter", show);
    element.addEventListener("click", select);
    if (route) {
      element.addEventListener("pointerleave", restorePinned);
      element.addEventListener("blur", restorePinned);
    }
    element.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); }
    });
  }

  function render() {
    const mode = field("view").value;
    const scope = field("scope").value;
    const modes = mode === "compare" ? ["reference", "optimal"] : [mode];
    const selected = views.find(v => v[0] === mode);
    const routeData = scope === "domestic" ? study.domestic : study.extended;
    const limit = +field("min").value;
    const grade = field("fibre").value;
    const match = (key, value) => field(key).value === "*" || field(key).value === value;
    const filterFacility = f => match("region", f.region) && match("company", f.company_name) && match("facility", f.facility_type);
    const arcs = routeData.filter(a => (grade === "*" || a.fibre === grade) &&
      (scope !== "external" || a.scope === "extended") && (filterFacility(facilityById[a.origin]) || filterFacility(facilityById[a.destination])));
    const drawnFacilities = study.facilities.filter(f => (scope !== "domestic" || f.province === province) &&
      (scope !== "external" || arcs.some(a => [a.origin, a.destination].includes(f.facility_id))) &&
      (filterFacility(f) || ((mode !== "geo" && mode !== "volume") && arcs.some(a => [a.origin, a.destination].includes(f.facility_id)))));
    const t = +slider.value / 100;
    const interpolated = a => (1 - t) * a.reference_odmt + t * a.optimized_odmt;
    const volume = (f, direction) => grade === "*" ? f["estimated_residue_" + direction] : f[direction + "_" + grade];
    const descriptions = {reference: "Empirically reconstructed reference", optimal: "Optimized allocation",
      transition: "Illustrated reallocation", delta: "Change in shipment", closure: "Closure scenario"};
    const byMode = {reference:a => a.reference_odmt, optimal:a => a.optimized_odmt, transition:interpolated,
      delta:a => a.difference_odmt, closure:a => a.disruption_odmt};
    if (lastModes !== modes.join()) {
      columns.replaceChildren();
      columns.classList.toggle("single", modes.length === 1);
      panes = modes.map(m => makePane(columns, map, descriptions[m] || selected[1]));
      panes.forEach(wire);
      lastModes = modes.join();
    }
    const unsupported = scope !== "domestic" && mode === "closure";
    const zero = !unsupported && mode in byMode && !arcs.some(a => Math.abs(byMode[mode](a)) >= Math.max(limit,0.01));
    $("[data-summary]", container).textContent = selected[2] + (unsupported ? " Select Domestic to view the disruption scenario." :
      zero ? " No flows meet these filters." : "");
    $("[data-slide]", container).hidden = mode !== "transition";
    $("[data-total]", container).value = mode === "transition" ?
      "Filtered freight " + money(arcs.reduce((n, a) => n + interpolated(a) * a.cost_cad_odmt, 0), 2) : "";
    const legends = Object.entries(types).filter(([key]) => drawnFacilities.some(f => f.facility_type === key)).map(([key,label]) =>
      button('<svg viewBox="-7 -7 14 14" fill="' + fill[key] + '" aria-hidden="true">' + shape[key] + '</svg>', label));
    if (mode === "delta") legends.push(
      button(swatch("#327557"), "Increase"),
      button(swatch("#ad6148"), "Decrease"),
      button(swatch("#327557", "", 3.2, "8 3"), "New link"),
      button(swatch("#ad6148", "", 3.2, "4 4"), "Dropped link"),
    );
    else if (!["geo", "volume", "road", "savings"].includes(mode)) {
      legends.push(...Object.entries(fibres).filter(([f]) => grade === "*" || f === grade).map(([f, name]) =>
        button(swatch(colors[f], "route-" + f), name)));
    }
    if (mode === "road") legends.push(button(swatch("#8b9281", "", 1.4), "Eligible truck route"));
    if (mode in byMode || mode === "compare") {
      const heading = mode === "delta" ? "Annual change in ODMT" : "Annual shipment in ODMT";
      legends.push('<span class="legend-quantity">' + heading + ' · ' +
        swatch("#556c63", "", routeWidth(10000)) + '10,000 · ' + swatch("#556c63", "", routeWidth(100000)) + '100,000</span>');
    }
    if (mode === "savings") legends.push(button("●", "Regional saving (+)"), button("○", "Regional cost increase (−)"));
    if (mode === "volume") legends.push(button("◌", "Area represents annual contestable ODMT"));
    $(".legend", container).innerHTML = legends.join("");

    panes.forEach((pane, ix) => {
      const m = modes[ix];
      pane.paths.replaceChildren();
      pane.sites.replaceChildren();
      pane.routes.clear();
      const eligible = ["geo","volume","savings"].includes(m) || unsupported ? [] : arcs
        .filter(a => m === "road" || Math.abs(byMode[m](a)) >= Math.max(limit, 0.01))
        .sort((a,b) => {
          if (m === "road") return 0;
          const quantityOrder = Math.abs(byMode[m](b)) - Math.abs(byMode[m](a));
          // Draw the continuous paths first so their shared corridors can still show dashes and dots.
          return m === "delta" ? quantityOrder : gradeOrder[a.fibre] - gradeOrder[b.fibre] || quantityOrder;
        });
      const seen = new Set();
      for (const a of eligible) {
        const path = map.routes[a.route_id];
        if (!path || (m === "road" && seen.has(a.route_id))) continue;
        seen.add(a.route_id);
        const qty = m === "road" ? 0 : byMode[m](a);
        const color = m === "road" ? "#8b9281" : m === "delta" ? (qty > 0 ? "#327557" : "#ad6148") : colors[a.fibre];
        const gradeClass = m === "road" || m === "delta" ? "" : " route-" + a.fibre;
        const attrs = {class: "flow" + gradeClass, d: path, stroke: color,
          "stroke-opacity": m === "road" ? ".45" : gradeClass && a.fibre !== "chips" ? ".94" : ".73",
          "stroke-width": m === "road" ? 1.1 : routeWidth(qty)};
        if (m === "delta" && a.optimized_odmt < .01) attrs["stroke-dasharray"] = "4 4";
        if (m === "delta" && a.reference_odmt < .01) attrs["stroke-dasharray"] = "8 3";
        const line = svg("g", {class:"route-focus", "data-arc": a.arc_id, "data-fibre": a.fibre});
        line.append(svg("path", attrs), svg("path", {class: "flow-hit", d: path}));
        const routeName = facilityById[a.origin].facility_name + " → " + facilityById[a.destination].facility_name;
        const state = qty === 0 ? "" : "<p>" + esc(descriptions[m]) + " · " + odmt(qty) + " · " + money(qty * a.cost_cad_odmt, 3) + " at modelled freight rates</p>";
        const description = "<p><strong>" + esc(routeName) + "</strong> · " + esc(fibres[a.fibre]) + "</p>" + state +
          "<p>" + fmt(a.loaded_km,1) + " km loaded · " + fmt(a.empty_km,1) + " km return · C$" + fmt(a.cost_cad_odmt,2) + "/ODMT</p>" +
          "<p>Reference " + odmt(a.reference_odmt) + " · Optimized " + odmt(a.optimized_odmt) + " · Change " + odmt(a.difference_odmt) + "</p>" +
          "<p>" + esc(a.route_method) + "</p>";
        pane.routes.set(a.arc_id, {attributes: attrs, description, element: line});
        inspect(line, description, routeName + ", " + fibres[a.fibre], {id: a.arc_id, pane});
        pane.paths.append(line);
      }
      const regional = {};
      for (const a of arcs) {
        const region = facilityById[a.origin].region;
        regional[region] = (regional[region] || 0) - a.difference_odmt * a.cost_cad_odmt;
      }
      const labelled = new Set();
      for (const f of drawnFacilities) {
        const kind = f.facility_type;
        const direction = kind === "sawmill" ? "supply" : "demand";
        const q = volume(f, direction);
        const group = svg("g", {class:"map-site", "data-id": f.facility_id});
        let mark = "";
        if (m === "volume" && q > 0) mark = '<circle class="metric-halo" r="' + (22 * Math.sqrt(q / 260000)) + '" fill="' + fill[kind] + '" stroke="' + fill[kind] + '"/>';
        if (m === "savings" && kind === "sawmill" && !labelled.has(f.region) && f.region in regional) {
          const saved = regional[f.region];
          mark = '<circle class="metric-halo" r="' + (7 + 9 * Math.sqrt(Math.abs(saved) / 1e6)) + '" fill="' + (saved >= 0 ? "#499064" : "#b47760") + '" stroke="' + (saved >= 0 ? "#27724a" : "#a25740") + '"/>';
          labelled.add(f.region);
        }
        group.innerHTML = mark + '<g class="site-symbol" fill="' + fill[kind] + '" stroke="#fffefa" stroke-width="1.28">' + shape[kind] + '</g>';
        const note = m === "savings" && f.region in regional ? "<p>" + esc(f.region) + " source attribution · " + money(regional[f.region], 2) + "</p>" : "";
        inspect(group, "<p><strong>" + esc(f.facility_name) + "</strong> · " + esc(f.company_name) + " · " + esc(f.municipality) +
          "</p><p>" + esc(types[kind]) + " · " + esc(f.operational_status) + "</p><p>Estimated annual " + direction + " · " + odmt(q) + "</p>" + note +
          "<p>Reported point location and modelled supply or demand. " + refLink(f.coordinate_source) + refLink(f.data_source_id) + "</p>", f.facility_name);
        pane.sites.append(group);
      }
    });
    if (!panes.some(pane => pane.routes.has(pinnedRoute))) {
      if (pinnedRoute) inspector.innerHTML = "<p>The selected route is excluded by the current filters.</p>";
      pinnedRoute = pinnedPane = null;
    }
    restorePinned();
    reposition();
  }
  $$(".atlas-controls select", container).forEach(element => element.addEventListener("change", render));
  slider.addEventListener("input", render);
  $$("[data-pan]", container).forEach(b => b.addEventListener("click", () => {
    if (b.dataset.pan === "reset") { Object.assign(camera,{x:0,y:0,z:1}); reposition(); }
    else zoom(b.dataset.pan === "+" ? 1.28 : 1 / 1.28);
  }));
  render();
}
