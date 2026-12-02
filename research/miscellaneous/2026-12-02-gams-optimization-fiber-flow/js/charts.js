import {$, $$, asset, esc, fmt, money, odmt, pct, fibres, colors, provinces, table} from "./common.js";

const industrialArt = asset("figures/industrial.svg");
function illustration(id, x, y, width) {
  const height = .6 * width;
  return '<use href="' + industrialArt + '#' + id + '" x="' + (x-width/2) + '" y="' + (y-height/2) +
    '" width="' + width + '" height="' + height + '"/>';
}

export function cascade() {
  const choices = {chips: ["pulp", "paper"], fines: ["panel", "pellet", "energy"], bark: ["energy"]};
  const captions = {
    chips: "Clean softwood chips can supply pulp mills and integrated paper mills equipped to process virgin fibre. Acceptance depends on species, chip dimensions and cleanliness. Plants that purchase pulp or process recovered paper may have no direct chip requirement.",
    fines: "Sawdust and planer shavings can supply compatible medium-density fibreboard, pellet and industrial heating plants. Particle shape and moisture affect storage and processing. Low bulk density can limit the dry mass that fits in a trailer, increasing freight per dry tonne.",
    bark: "Bark and hog fuel can supply compatible boilers, cogeneration plants and other bioenergy facilities. Variability in moisture, ash and contaminants limits their suitability for pulping and many pellet processes.",
  };
  const controller = $("#cascade-controls");
  const frame = $("#cascade-drawing");
  let current = "chips";
  const query = matchMedia("(max-width: 540px)");
  const keys = ["logs","sawmill","lumber","truck","pulp","paper","panel","pellet","energy"];
  const labels = ["Harvested logs","Sawmill","Lumber","Truck network","Pulp mill","Integrated paper mill","Engineered wood","Pellet manufacturing","Bioenergy"];
  controller.innerHTML = Object.entries(fibres).map(([key,label]) => '<button type="button" data-fibre="' + key + '">' + esc(label) + '</button>').join("");
  function draw() {
    const compact = query.matches;
    const l = compact ? [[57,36],[175,36],[293,36],[175,129],[82,226],[265,226],[63,321],[175,321],[285,321]] :
      [[83,165],[277,165],[277,54],[480,165],[737,37],[737,101],[737,165],[737,229],[737,293]];
    function connection(path, attribute, value) {
      return '<g class="cascade-branch" data-cascade-' + attribute + '="' + value + '"><path class="cascade-track" d="' + path +
        '"/><path class="cascade-moving" d="' + path + '"/></g>';
    }
    function route(a,b) {
      const [x,y] = l[a], [u,v] = l[b];
      let path;
      if (!compact && a === 1 && b === 2) path = "M" + x + "," + (y-36) + "V" + (v+31);
      else if (compact && a === 1 && b === 3) path = "M" + x + "," + (y+42) + "V" + (v-30);
      else if (a <= 1) {
        const gap = compact ? 43 : 57;
        path = "M" + (x+gap) + "," + y + "H" + (u-gap);
      } else if (compact) {
        path = "M" + x + "," + (v-42) + "H" + u + "V" + (v-30);
      } else {
        path = "M610," + v + "H" + (u-50);
      }
      return connection(path, "branch", keys[b]);
    }
    // Shared trunks are drawn once so inactive arms cannot cover a live connection.
    const spine = compact ? [["M175,172V184","*"],["M175,184V279","panel pellet energy"]] :
      [["M539,165H610","*"],["M610,165V101","pulp paper"],["M610,101V37","pulp"],
       ["M610,165V229","pellet energy"],["M610,229V293","energy"]];
    const lines = route(0,1) + route(1,2) + route(1,3) +
      spine.map(([path, grades]) => connection(path, "spine", grades)).join("") +
      keys.slice(4).map((_,i) => route(3,i+4)).join("");
    const nodes = keys.map((key,i) => {
      const [x,y] = l[i];
      const sideLabel = !compact && i >= 4;
      const width = compact ? 87 : i >= 4 ? 96 : 113;
      const labelY = i === 2 && !compact ? -37 : compact ? 36 : 47;
      const label = compact && key === "pellet" ? "Pellet plant" : labels[i];
      return '<g class="cascade-node" data-cascade-node="' + key + '" transform="translate(' + x + ',' + y + ')">' +
        illustration(key,0,0,width) + '<text class="cascade-label" ' +
        (sideLabel ? 'x="55" y="4" text-anchor="start"' : 'y="' + labelY + '" text-anchor="middle"') + '>' + label + '</text></g>';
    }).join("");
    frame.innerHTML = '<svg class="cascade-svg" role="img" viewBox="' +
      (compact ? "0 0 350 365" : "0 0 950 326") + '">' + lines + nodes + '</svg>';
    update();
  }
  function update() {
    const active = choices[current];
    const destinations = new Set(keys.slice(4));
    for (const branch of $$("[data-cascade-branch]",frame)) {
      const key = branch.dataset.cascadeBranch;
      branch.classList.toggle("cascade-active", key === "sawmill" || key === "truck" || active.includes(key));
    }
    for (const trunk of $$("[data-cascade-spine]",frame)) {
      const targets = trunk.dataset.cascadeSpine;
      trunk.classList.toggle("cascade-active", targets === "*" || targets.split(" ").some(key => active.includes(key)));
    }
    for (const node of $$("[data-cascade-node]",frame)) {
      const key = node.dataset.cascadeNode;
      node.classList.toggle("inactive", destinations.has(key) && !active.includes(key));
    }
    $("svg",frame).setAttribute("aria-label", fibres[current] + " can reach " + active.map(key => labels[keys.indexOf(key)]).join(", "));
    $("#cascade-note").innerHTML = "<strong>" + esc(fibres[current]) + "</strong><p>" + captions[current] +
      '</p><p class="figure-note">Highlighted branches identify compatible uses. The animation depicts eligibility without encoding shipment quantities.</p>';
    $$("button", controller).forEach(b => b.setAttribute("aria-pressed", b.dataset.fibre === current));
  }
  $$("button",controller).forEach(b => b.addEventListener("click", () => { current = b.dataset.fibre; update(); }));
  query.addEventListener("change", draw);
  draw();
}

export function balance() {
  const box = $("#balance");
  box.innerHTML = '<div class="balance-toolbar"><label>Dry lumber recovery <input name="recovery" aria-label="Dry lumber recovery" type="range" min="40" max="60" value="50"><output></output></label>' +
    '<label>Lumber utilisation <input name="utilisation" aria-label="Lumber utilisation" type="range" min="45" max="95" value="72"><output></output></label></div><div class="balance-bar"></div><div class="balance-key"></div><p class="figure-note" data-mass></p>';
  const [recovery, utilisation] = $$("input",box);
  const draw = () => {
    const lumber = 200 * 2359.737216 * (+utilisation.value / 100) * .43;
    const total = lumber / (+recovery.value / 100);
    const remaining = total - lumber;
    const grades = [["Lumber",lumber,"#356251"],["Chips",remaining*.5,colors.chips],["Fines",remaining*.21,colors.fines],
      ["Bark",remaining*.15,colors.bark],["Other",remaining*.14,"#8e9d8d"]];
    $(".balance-bar",box).innerHTML = grades.map(([k,v,c]) => '<span title="' + k + ' · ' + odmt(v) + '" style="width:' + (v/total*100) + '%;background:' + c + '"></span>').join("");
    $(".balance-key",box).innerHTML = grades.map(([k,v,c]) => '<span><i style="background:' + c + '"></i>' + k + " " + fmt(v/1000,1) + "k ODMT</span>").join("");
    $$("output",box).forEach((o,i) => o.value = (i ? utilisation : recovery).value + "%");
    $("[data-mass]",box).textContent = "Illustrative 200 MMfbm sawmill · " + odmt(total) + " of dry log input · mass-balance residual 0 ODMT.";
  };
  [recovery, utilisation].forEach(s => s.addEventListener("input",draw));
  draw();
}

export function matrixDemo() {
  const box = $("#matrix-demo");
  const rows = ["Sawmill A","Sawmill B","Pulp mill A","Pulp mill B"];
  const connections = rows.slice(0,2).flatMap(from => rows.slice(2).map(to => from + " → " + to));
  box.innerHTML = '<div class="balance-toolbar"><label>Shipment variable <select>' +
    connections.map((v,i) => '<option value="' + i + '">' + v + '</option>').join("") +
    '</select></label><output class="shipment-symbol" aria-live="polite"></output></div>' +
    '<div class="matrix-layout"><div class="matrix-graph"></div><div class="matrix-column"></div></div>' +
    '<p class="figure-note" data-column-explanation></p><p class="figure-note">The two nonzero entries belong to capacity rows in the stacked matrix. A conventional signed node–arc matrix assigns opposite signs to the same flow at its endpoints.</p>';
  const select = $("select",box);
  const [graph, matrix] = $(".matrix-layout",box).children;
  const math = (tex, fallback) => window.katex ? window.katex.renderToString(tex) : fallback;
  const facilities = [
    ["sawmill",91,86,"i₁"], ["sawmill-b",91,198,"i₂"],
    ["pulp",465,86,"j₁"], ["pulp-b",465,198,"j₂"],
  ];
  const draw = () => {
    const active = +select.value;
    const from = Math.floor(active/2);
    const to = active % 2;
    function edge(i) {
      const y = facilities[Math.floor(i/2)][2] + (i%2 ? 5 : -5);
      const v = facilities[2+i%2][2] + (i >= 2 ? 5 : -5);
      const style = i === active ? " matrix-selected" : "";
      return '<path class="matrix-edge' + style + '" d="M154,' + y + 'C248,' + y + ' 305,' + v + ' 402,' + v +
        '" marker-end="url(#matrix-arrow' + (style ? "-selected" : "") + ')"/>';
    }
    graph.innerHTML = '<svg class="matrix-svg" role="img" aria-label="Teaching network. Selected shipment ' + esc(connections[active]) +
      '" viewBox="0 0 556 245"><defs>' +
      '<marker id="matrix-arrow" markerWidth="6" markerHeight="8" refX="5" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 1L5 4 0 7" fill="none" stroke="#87978c"/></marker>' +
      '<marker id="matrix-arrow-selected" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L9 5 0 10Z" fill="#356649"/></marker></defs>' +
      '<text class="matrix-group" x="91" y="22">Supplying sawmills</text><text class="matrix-group" x="465" y="22">Receiving pulp mills</text>' +
      connections.map((_,i) => i === active ? "" : edge(i)).join("") + edge(active) +
      facilities.map(([art,x,y,symbol],i) => '<g class="matrix-facility' + (i === from || i === 2+to ? ' matrix-endpoint' : '') +
        '"><rect x="' + (x-62) + '" y="' + (y-44) + '" width="124" height="86" rx="8"/>' +
        illustration(art,x,y-7,117) + '<text x="' + x + '" y="' + (y+34) + '">' + rows[i] + ' · ' + symbol + '</text></g>').join("") + '</svg>';
    const bits = rows.map((_,i) => Number(i === from || i === 2+to));
    const notation = "x_{i_{" + (from+1) + "}j_{" + (to+1) + "}}";
    $("output",box).innerHTML = math(notation, "x, " + connections[active]);
    matrix.innerHTML = '<p class="column-symbol">' + math("B_{\\cdot,a}", "Column of B") + '</p>' +
      table(["Constraint row","Coefficient"], rows.map((s,i) => [s,bits[i]]));
    $$("tbody tr",matrix).forEach((row,i) => row.classList.toggle("matrix-nonzero", bits[i] === 1));
    $("[data-column-explanation]",box).textContent = "Each unit shipped on this arc uses one unit of " + rows[from] +
      "’s supply and fulfils one unit of " + rows[2+to] + "’s demand. The other two rows have zero coefficients.";
  };
  select.addEventListener("change",draw);
  draw();
}

const palette = ["#92705c", "#2c7658"];
export function lineChart(element, series, {xlabel, ylabel, xformat = n => fmt(n), yformat = n => fmt(n)} = {}) {
  const all = series.flatMap(s => s.values);
  let minX = Math.min(...all.map(p => p[0]));
  let maxX = Math.max(...all.map(p => p[0]));
  if (minX === maxX) {
    const slack = Math.max(1, Math.abs(minX) * .025);
    minX -= slack;
    maxX += slack;
  }
  const minY = Math.min(...all.map(p => p[1]), 0);
  const maxY = Math.max(...all.map(p => p[1])) || 1;
  const xx = x => 78 + 552 * (x-minX) / (maxX-minX || 1);
  const yy = y => 184 - 145 * (y-minY) / (maxY-minY || 1);
  const ticks = Array.from({length:5},(_,i) => i / 4);
  const axes = ticks.map(t => {
    const y = minY + t*(maxY-minY), x = minX + t*(maxX-minX);
    return '<path class="axis" d="M78,' + yy(y) + 'H630"/><text x="70" y="' + (yy(y)+4) + '" text-anchor="end">' + esc(yformat(y)) +
      '</text><text x="' + xx(x) + '" y="204" text-anchor="middle">' + esc(xformat(x)) + '</text>';
  }).join("");
  const paths = series.map((s,i) => {
    const col = s.color || palette[i % palette.length];
    return '<polyline class="plot-line" stroke="' + col + '" points="' + s.values.map(([x,y]) => xx(x)+","+yy(y)).join(" ") + '"/>' +
      s.values.map(([x,y,label]) => '<circle class="plot-point" cx="' + xx(x) + '" cy="' + yy(y) + '" r="3.6" fill="' + col + '"><title>' +
        esc(s.name + " · " + xformat(x) + " · " + yformat(y) + (label ? " · " + label : "")) + '</title></circle>').join("");
  }).join("");
  element.innerHTML = '<div class="compact-chart"><svg class="plot" role="img" aria-label="' + esc(ylabel + " by " + xlabel) +
    '" viewBox="0 0 670 231"><text x="78" y="17">' + esc(ylabel) + '</text>' + axes + paths +
    '<text x="352" y="226" text-anchor="middle">' + esc(xlabel) + '</text></svg><div class="legend">' + series.map((s,i) =>
      '<span><b style="color:' + (s.color || palette[i%palette.length]) + '">━</b> ' + esc(s.name) + '</span>').join("") + '</div></div>';
}

const sankeyLineHeight = 15;
const sankeyNodeGap = 4;
const optimizedChips = "#a8cf9a";

function wrapFacilityName(name, context, width) {
  const lines = [];
  let line = "";
  for (const word of name.split(/\s+/)) {
    const next = line ? line + " " + word : word;
    if (line && context.measureText(next).width > width) {
      lines.push(line);
      line = word;
    } else {
      line = next;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function sankeyPair(arcs, sites, width, context) {
  const cases = ["reference_odmt", "optimized_odmt"].map(key => {
    const links = arcs.filter(arc => arc[key] > .01);
    return {key, links, total: links.reduce((sum, arc) => sum + arc[key], 0)};
  });
  const minGutter = Math.min(96, width * .4);
  const gutter = Math.min(166, Math.floor(Math.max(minGutter, width * .34)));
  const leftX = gutter, rightX = width - gutter;
  const nodeWidth = 5;
  const scale = (156 * width / 450) / (Math.max(...cases.map(item => item.total)) || 1);

  const endpoints = ["origin", "destination"].map(end => ({
    end, order: [...new Set(arcs.map(arc => arc[end]))],
  }));
  function column(links, key, {end, order}) {
    const totals = new Map();
    for (const arc of links) totals.set(arc[end], (totals.get(arc[end]) ?? 0) + arc[key]);
    return new Map(order.filter(id => totals.has(id)).map(id => {
      const total = totals.get(id);
      const name = sites[id].facility_name;
      const lines = wrapFacilityName(name, context, gutter - nodeWidth - 15);
      const height = total * scale;
      return [id, {name, lines, height, total, slot: Math.max(height, lines.length * sankeyLineHeight + 2)}];
    }));
  }
  const columns = cases.map(({links,key}) => endpoints.map(endpoint => column(links,key,endpoint)));
  function span(nodes) {
    return [...nodes.values()].reduce((sum, node) => sum + node.slot, 0) + Math.max(0,nodes.size-1) * sankeyNodeGap;
  }
  const maxNodes = Math.max(...columns.flat().map(nodes => nodes.size));
  // Allow 20% more plotting height, with extra room if wrapped labels require it.
  const height = Math.ceil(Math.max((192 + 7 * maxNodes) * width / 450 * 1.2, ...columns.flat().map(nodes => span(nodes) + 28)));
  const control1 = leftX + (rightX - leftX) * .48;
  const control2 = rightX - (rightX - leftX) * .48;

  return cases.map(({links,key}, i) => {
    const [origins, destinations] = columns[i];
    for (const nodes of [origins, destinations]) {
      let y = (height - span(nodes)) / 2;
      for (const node of nodes.values()) {
        node.centre = y + node.slot / 2;
        node.top = node.centre - node.height / 2;
        node.next = node.top;
        y += node.slot + sankeyNodeGap;
      }
    }
    const ribbons = links.map(arc => {
      const left = origins.get(arc.origin), right = destinations.get(arc.destination);
      const thickness = arc[key] * scale;
      const topL = left.next, topR = right.next;
      left.next += thickness;
      right.next += thickness;
      // Both boundaries use the same curve translated by the physical flow width.
      const d = [
        "M",leftX,topL,"C",control1,topL,control2,topR,rightX,topR,
        "L",rightX,right.next,"C",control2,right.next,control1,left.next,leftX,left.next,"Z",
      ].join(" ");
      const title = left.name + " → " + right.name + " · " + fibres[arc.fibre] + " · " + odmt(arc[key]);
      const colour = i && arc.fibre === "chips" ? optimizedChips : colors[arc.fibre];
      return '<path class="sankey-ribbon" data-arc="' + esc(arc.arc_id) + '" data-grade="' + esc(arc.fibre) +
        '" d="' + d + '" fill="' + colour + '" tabindex="0" role="img" aria-label="' + esc(title) +
        '"><title>' + esc(title) + '</title></path>';
    }).join("");
    function mark(nodes, x, labelX, anchor) {
      return [...nodes.values()].map(node => {
        const baseline = node.centre - (node.lines.length - 1) * sankeyLineHeight / 2 + 4;
        return '<g><rect x="' + x + '" width="' + nodeWidth + '" y="' + node.top + '" height="' + node.height +
          '" fill="' + (i ? "#62945d" : "#9a725c") + '"><title>' + esc(node.name + " · " + odmt(node.total)) + '</title></rect>' +
          '<text class="sankey-label" text-anchor="' + anchor + '" x="' + labelX + '" y="' + baseline +
          '" aria-label="' + esc(node.name) + '">' + node.lines.map((line, index) =>
            '<tspan x="' + labelX + '" dy="' + (index ? sankeyLineHeight : 0) + '">' + esc(line) + '</tspan>').join(" ") + '</text></g>';
      }).join("");
    }
    const label = i ? "Optimized" : "Reconstructed";
    return '<svg viewBox="0 0 ' + width + ' ' + height + '" role="group" aria-label="' + label + ' flows by mill">' +
      (links.length ? ribbons + mark(origins,leftX-nodeWidth,leftX-nodeWidth-6,"end") +
        mark(destinations,rightX,rightX+nodeWidth+6,"start") :
        '<text x="' + width/2 + '" y="' + height/2 + '" text-anchor="middle">No positive shipments under this filter.</text>') + '</svg>';
  });
}

function matrixMarkup(arcs, sites) {
  const sources = [...new Set(arcs.map(a => a.origin))];
  const destinations = [...new Set(arcs.map(a => a.destination))];
  const mx = Math.max(...arcs.map(a => a.loaded_km));
  return '<div class="table-wrap" tabindex="0"><table><thead><tr><th scope="col">Loaded km</th>' +
    destinations.map(k => '<th scope="col">' + esc(sites[k].facility_name) + '</th>').join("") + '</tr></thead><tbody>' +
    sources.map(i => '<tr><th scope="row">' + esc(sites[i].facility_name) + '</th>' + destinations.map(j => {
      const a = arcs.find(a => a.origin === i && a.destination === j);
      return a ? '<td class="num" style="background:rgba(64,125,87,' + (.06+.32*a.loaded_km/mx) + ')">' + fmt(a.loaded_km,1) + '</td>' :
        '<td aria-label="No eligible route">–</td>';
    }).join("") + '</tr>').join("") + '</tbody></table></div>';
}

function utilisation(study,key) {
  const arcs = study.domestic;
  const sources = key === "origin";
  const field = sources ? "estimated_residue_supply" : "estimated_residue_demand";
  return '<div class="mini-bars">' + study.facilities.filter(f => f.province === f.study_province && f[field] > 0).map(f => {
    const vals = ["reference_odmt","optimized_odmt"].map(k => arcs.filter(a => a[key] === f.facility_id).reduce((n,a) => n+a[k],0)/f[field]);
    return '<div class="mini-row"><span>' + esc(f.facility_name) + '</span><div class="mini-track" title="Optimized ' +
      pct(vals[1]) + ', reference ' + pct(vals[0]) + '"><i style="width:' + Math.min(vals[1]*100,100) +
      '%"></i></div><b>' + pct(vals[1]) + '</b></div>';
  }).join("") + '</div>';
}

export function flowAnalysis(element, study) {
  const sites = Object.fromEntries(study.facilities.map(f => [f.facility_id,f]));
  const controlId = element.id + "-grade";
  element.innerHTML = '<figure class="panel"><figcaption>Annual fibre allocation by grade</figcaption><div class="balance-toolbar sankey-controls">' +
    '<label for="' + controlId + '">Grade</label><select id="' + controlId + '"><option value="all">All grades</option>' +
    Object.entries(fibres).map(([k,v]) => '<option value="' + k + '">' + esc(v) + '</option>').join("") +
    '</select></div><div class="figure-pair sankeys">' +
    '<div class="sankey-card sankey-reference"><h4>Reconstructed</h4><div class="sankey-plot"></div></div>' +
    '<div class="sankey-card sankey-optimized"><h4>Optimized</h4><div class="sankey-plot"></div></div></div>' +
    '<div class="legend sankey-legend"></div><p class="figure-note">Ribbon width represents annual tonnage. For the selected grade, both diagrams use the same ODMT scale. Hover over a ribbon for its mills and tonnage.</p></figure>' +
    '<details class="panel blue"><summary>Loaded distance matrix and network connectivity</summary><div class="matrix-data"></div></details>' +
    '<details class="panel green"><summary>Facility supply utilisation and demand fulfilment</summary><div class="figure-pair"><div><strong>Sawmill supply used</strong>' +
    utilisation(study,"origin") + '</div><div><strong>Receiver demand served</strong>' + utilisation(study,"destination") + '</div></div></details>';
  const select = $(".sankey-controls select",element);
  const plots = $$(".sankey-plot",element);
  const context = document.createElement("canvas").getContext("2d");
  context.font = '12px "Segoe UI", system-ui, sans-serif';
  let filtered = study.domestic;
  let lastWidth = 0;
  function drawPlots() {
    lastWidth = Math.min(...plots.map(plot => plot.clientWidth));
    if (!lastWidth) return;
    const diagrams = sankeyPair(filtered, sites, lastWidth, context);
    plots.forEach((plot,i) => { plot.innerHTML = diagrams[i]; });
  }
  const draw = () => {
    const grade = select.value;
    filtered = study.domestic.filter(arc => grade === "all" || arc.fibre === grade);
    drawPlots();
    const legend = grade === "all" || grade === "chips" ? [
      [colors.chips, "Reconstructed softwood chips"], [optimizedChips, "Optimized softwood chips"],
    ] : [];
    for (const secondary of ["fines","bark"]) {
      if (grade === "all" || grade === secondary) legend.push([colors[secondary], fibres[secondary]]);
    }
    $(".sankey-legend",element).innerHTML = legend.map(([colour,label]) =>
      '<span><i style="background:' + colour + '"></i>' + esc(label) + '</span>').join("");
    $(".matrix-data",element).innerHTML = matrixMarkup(filtered,sites) + '<p class="figure-note">Darker cells indicate longer recommended loaded hauls. ' +
      study.summary.domestic.pairs + ' domestic route pairs across all grades. Dashes mark ineligible links for the selected grade.</p>';
  };
  select.addEventListener("change",draw);
  draw();
  const resize = new ResizeObserver(() => {
    if (Math.min(...plots.map(plot => plot.clientWidth)) !== lastWidth) drawPlots();
  });
  resize.observe(plots[0]);
}

export function distributions(node, studies) {
  node.innerHTML = '<div class="chart-toolbar"><label>Province <select><option value="BC">British Columbia</option><option value="ON">Ontario</option></select></label>' +
    '<label>Measure <select><option value="distance">Shipment cumulative share</option><option value="cost">Cumulative freight cost</option></select></label></div><div data-curve></div>' +
    '<p class="figure-note">At each distance, the curves accumulate the share of tonnage or total freight expenditure on routes with loaded hauls at or below that threshold. Comparing the curves indicates how optimization redistributes deliveries across haul distances.</p>';
  const [province, metric] = $$("select",node);
  const draw = () => {
    const arcs = studies[province.value].domestic.toSorted((a,b) => a.loaded_km-b.loaded_km);
    const cost = metric.value === "cost";
    const values = ["reference","optimized"].map((name,i) => {
      let sum = 0;
      const total = arcs.reduce((t,a) => t+a[name+"_odmt"],0);
      return {name:i ? "Optimized" : "Reconstructed",values:[[0,0],...arcs.filter(a => a[name+"_odmt"] > .01).map(a => {
        sum += cost ? a[name+"_cost_cad"] : a[name+"_odmt"] / total;
        return [a.loaded_km,sum];
      })]};
    });
    lineChart($("[data-curve]",node),values,{xlabel:"Loaded distance (km)",ylabel:cost?"Cumulative freight (CAD)":"Cumulative share of ODMT",yformat:cost ? n => money(n,0) : pct});
  };
  [province,metric].forEach(s => s.addEventListener("change",draw));
  draw();
}

export function waterfall(node, reference, optimized) {
  const saving = reference - optimized;
  const h = v => 132*v/reference;
  node.innerHTML = '<svg class="plot" role="img" aria-label="Freight waterfall: reference, savings, and optimized cost" viewBox="0 0 370 187">' +
    '<path class="axis" d="M18,154H352"/>' +
    [[38,reference,0,"Reference","#947665"],[154,saving,optimized,"Savings","#87ab8b"],[270,optimized,0,"Optimized","#2c7658"]].map(([x,y,base,txt,c]) =>
      '<rect x="' + x + '" y="' + (153-h(base+y)) + '" width="64" height="' + h(y) + '" rx="4" fill="' + c + '"/><text x="' + (x+32) +
      '" y="' + Math.max(12,146-h(base+y)) + '" text-anchor="middle">' + money(y) + '</text><text x="' + (x+32) +
      '" y="175" text-anchor="middle">' + txt + '</text>').join("") +
    '<path d="M102,' + (153-h(reference)) + 'H154M218,' + (153-h(optimized)) + 'H270" stroke="#939f92" fill="none" stroke-dasharray="4 3"/></svg>';
}

export function contractPlot(node, studies) {
  const series = Object.entries(studies).map(([p,s]) => ({name: provinces[p],values:s.scenarios.filter(r => r.family === "contract")
    .map(r => [r.retained, Math.max(0,r.scenario_savings_cad)])}));
  lineChart(node,series,{xlabel:"Share of reconstructed flow retained",ylabel:"Annual savings (CAD)",xformat:pct,yformat:n => money(n,0)});
}

export function carbonPlot(node, studies) {
  node.innerHTML = '<div class="chart-toolbar"><label>Province <select><option value="BC">British Columbia</option><option value="ON">Ontario</option></select></label></div><div data-curve></div><p class="figure-note" data-carbon-note></p>';
  const select = $("select",node);
  const draw = () => {
    const scenarios = studies[select.value].scenarios.filter(x => x.family === "carbon");
    lineChart($("[data-curve]",node),[{name:provinces[select.value],values:scenarios.map(x => [x.emissions,x.cost,"C$"+fmt(x.carbon)+"/t CO₂"]).sort((a,b)=>a[0]-b[0])}],
      {xlabel:"Annual tailpipe CO₂ (tonnes)",ylabel:"Annual freight (CAD)",yformat:n=>money(n,0)});
    const initial = scenarios[0];
    const same = scenarios.every(s => Math.abs(s.emissions-initial.emissions) < 0.01 && Math.abs(s.cost-initial.cost) < 0.01);
    $("[data-carbon-note]",node).textContent = same ?
      "All five carbon values (C$0 to C$4,000/t CO₂) yield identical freight and emissions, so the tested frontier consists of one point." :
      "Each point records the freight expenditure and emissions of an allocation optimized at a tested carbon value.";
  };
  select.addEventListener("change",draw);
  draw();
}

export function sensitivityPlot(node, studies) {
  node.innerHTML = '<div class="chart-toolbar"><label>Stress test <select><option value="supply">Residue supply</option><option value="freight">Diesel price</option></select></label>' +
    '<label>Measure <select><option value="allocated">Throughput</option><option value="cost">Freight</option></select></label></div><div data-curve></div>';
  const [family, metric] = $$("select",node);
  const draw = () => {
    const material = family.value === "supply";
    const cost = metric.value === "cost";
    const data = Object.entries(studies).map(([p,s]) => ({
      name: provinces[p],
      values: [[0,s.summary.domestic.optimized[metric.value]],...s.scenarios.filter(row => row.family === family.value).map(row =>
        [(row[material ? "supply" : "fuel"] - 1),row[metric.value]])].sort((a,b) => a[0] - b[0]),
    }));
    lineChart($("[data-curve]",node),data,{xlabel:material?"Change in residue supply":"Change in diesel price",
      ylabel:cost?"Annual freight (CAD)":"Annual throughput (ODMT)",xformat:pct,
      yformat:cost ? n=>money(n,0) : n=>fmt(n/1000)+"k"});
  };
  [family,metric].forEach(el => el.addEventListener("change",draw));
  draw();
}
