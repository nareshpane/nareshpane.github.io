(() => {
  "use strict";
  const D = window.TENK, M = window.TENKModels;
  const art = new URL("../illustrations/", document.currentScript.src).href;
  const all = Object.keys(D.financial), industry = all.filter(t => t !== "JPM");
  const named = {AAPL:"Apple", XOM:"ExxonMobil", WMT:"Walmart", RCL:"Royal Caribbean", JPM:"JPMorganChase"};
  const colours = {AAPL:"#377467", XOM:"#995d41", WMT:"#60763f", RCL:"#3b7288", JPM:"#695984"};
  const labs = {};
  const last = (t, n = 1) => D.financial[t].periods.at(-n);
  const values = (t, n = 1) => last(t, n).values;
  const format = (n, digits = 0) => Number.isFinite(n) ? n.toLocaleString("en-US", {
    minimumFractionDigits: digits, maximumFractionDigits: digits}) : "—";
  const bn = n => Number.isFinite(n) ? format(n/1000, 1) : "—";
  const pct = (n, digits = 1) => Number.isFinite(n) ? format(100*n, digits) + "%" : "—";
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const link = (url, label) => '<a href="' + esc(url) + '">' + esc(label) + "</a>";
  const filing = (t, useIndex = false) => link(D.financial[t].issuer[useIndex ? "index" : "sec_url"], t + " Form 10-K");
  const methodSource = url => link(url, "Official SEC form");
  const choose = (name, label, options) => '<label>' + esc(label) + '<select name="' + name + '">' +
    options.map(o => Array.isArray(o) ? '<option value="' + esc(o[0]) + '">' + esc(o[1]) + '</option>' :
      '<option value="' + esc(o) + '">' + esc(named[o] ?? o) + '</option>').join("") + '</select></label>';
  const slider = (name, label, min, max, value, step = 1) => '<label>' + esc(label) +
    '<input type="range" name="' + name + '" min="' + min + '" max="' + max + '" step="' + step + '" value="' + value +
    '"><output data-for="' + name + '">' + format(value, step < 1 ? 1 : 0) + '</output></label>';
  const source = (text, links = "") => '<p class="source">' + esc(text) + (links ? ' ' + links : '') + "</p>";
  const output = text => '<div class="output">' + text + '</div>';
  const live = (node, controls, render) => {
    node.innerHTML = '<div class="controls">' + controls + '</div><div data-result></div>';
    const update = () => {
      const settings = {};
      for (const input of node.querySelectorAll("input, select")) {
        settings[input.name] = input.tagName === "SELECT" ? input.value : Number(input.value);
        if (input.type === "range") {
          node.querySelector('output[data-for="' + input.name + '"]').value = format(Number(input.value), Number(input.step) < 1 ? 1 : 0);
        }
      }
      node.querySelector("[data-result]").innerHTML = render(settings);
    };
    node.addEventListener("input", update);
    update();
  };
  const table = (caption, headers, rows, numeric = []) => '<div class="table-wrap"><table><caption>' +
    esc(caption) + '</caption><thead><tr>' + headers.map((h, i) => '<th scope="col"' + (numeric.includes(i) ? ' class="num"' : '') +
      '>' + esc(h) + '</th>').join("") + '</tr></thead><tbody>' + rows.map(row => '<tr>' +
      row.map((v, i) => i === 0 ? '<th scope="row">' + v + '</th>' :
        '<td' + (numeric.includes(i) ? ' class="num"' : '') + '>' + v + '</td>').join("") + '</tr>').join("") +
    '</tbody></table></div>';
  const details = (label, content) => '<details class="chart-data"><summary>' + esc(label) + '</summary>' + content + '</details>';
  const tiles = entries => '<div class="tiles">' + entries.map(([title, p]) => '<section class="tile"><h5>' + esc(title) +
    '</h5><p>' + p + '</p></section>').join("") + '</div>';
  function bars(rows, formatter = bn, palette = []) {
    const max = Math.max(1e-10, ...rows.map(row => Math.abs(row[1] ?? 0)));
    return '<div class="bars">' + rows.map(([label, value], i) => '<div class="bar"><span>' + esc(label) +
      '</span><div class="track" aria-hidden="true"><span class="fill' + (value < 0 ? ' negative' : '') + '" style="width:' +
      (100*Math.abs(value ?? 0)/max) + '%;' + (palette[i] ? 'background:' + palette[i] : '') +
      '"></span></div><strong>' + formatter(value) + '</strong></div>').join("") + '</div>';
  }
  function lineChart(list, labels, chartLabel) {
    const flat = list.flatMap(s => s.values).filter(Number.isFinite);
    if (!flat.length) return '<p>No observations for this measure.</p>';
    const floor = Math.min(0, ...flat), ceiling = Math.max(1, ...flat);
    const width = 650, height = 240, top = 18, bottom = 202, left = 68, right = 625;
    const x = i => left + i*(right-left)/Math.max(labels.length-1, 1);
    const y = n => bottom - (n-floor)*(bottom-top)/(ceiling-floor);
    const axis = Array.from({length:5}, (_, i) => {
      const n = floor+(ceiling-floor)*i/4;
      return '<path class="grid" d="M' + left + ' ' + y(n) + 'H' + right + '"/><text x="57" y="' +
        (y(n)+4) + '" text-anchor="end" font-size="12">' + format(n, Math.abs(ceiling) < 10 ? 1 : 0) + '</text>';
    }).join("");
    const paths = list.map(series => {
      let pen = false, d = "", points = "";
      series.values.forEach((v,i) => {
        if (!Number.isFinite(v)) { pen = false; return; }
        d += (pen ? 'L' : 'M') + x(i) + ' ' + y(v);
        pen = true;
        points += '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="4" fill="' + series.color + '"><title>' +
          esc(series.name + ", " + labels[i] + ", " + format(v, 2)) + '</title></circle>';
      });
      return '<path class="series" style="stroke:' + series.color + '" d="' + d + '"/>' + points;
    }).join("");
    const ticks = labels.map((v,i) => '<text x="' + x(i) + '" y="226" text-anchor="middle" font-size="12">' + esc(v) + '</text>').join("");
    return '<svg class="chart" viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="' + esc(chartLabel) + '">' +
      axis + paths + ticks + '<path class="cursor" d="M' + left + ' ' + top + 'V' + bottom + '" visibility="hidden"/></svg>';
  }
  function bridge(rows) {
    const width = 680, height = 230, base = 190;
    let total = 0;
    const points = rows.map(row => {
      const start = row[2] ? 0 : total;
      total = row[2] ? row[1] : total + row[1];
      return {label:row[0], start, end:total, total:row[2], delta:row[1]};
    });
    const high = Math.max(1,...points.map(p => Math.max(p.start,p.end)));
    const low = Math.min(0,...points.map(p => Math.min(p.start,p.end)));
    const x = i => 26 + i*(width-32)/points.length;
    const y = v => base - 154*(v-low)/(high-low);
    const columns = points.map((p,i) => {
      const top = Math.min(y(p.start),y(p.end));
      const tone = p.total ? "#336d60" : p.delta < 0 ? "#ab7259" : "#84a68d";
      return '<rect x="' + x(i) + '" y="' + top + '" width="' + Math.min(63, width/points.length-12) +
        '" height="' + Math.max(1,Math.abs(y(p.end)-y(p.start))) + '" rx="3" fill="' + tone + '"><title>' +
        esc(p.label + ", USD billions " + bn(p.delta)) + '</title></rect><text x="' + x(i) + '" y="' + (top-6) +
        '" font-size="13">' + bn(p.delta) + '</text><text x="' + x(i) + '" y="215" font-size="12">' + esc(p.label) + '</text>';
    }).join("");
    return '<svg class="chart" viewBox="0 0 680 230" role="img" aria-label="Bridge of reported and derived amounts in US dollars billions">' +
      '<path class="axis" d="M15 ' + y(0) + 'H665"/>' + columns + '</svg>' +
      details("View bridge as a table", table("USD billions", ["Step","Amount","After step"],
        points.map(p => [esc(p.label),bn(p.delta),bn(p.end)]), [1,2]));
  }

  const items = {
    "1":["I","Business","Products, markets, segments, competition and operations, including material human-capital information."],
    "1A":["I","Risk Factors","Material factors that make an investment in the registrant or offering speculative or risky."],
    "1B":["I","Unresolved Staff Comments","Qualifying material unresolved SEC staff comments, if applicable."],
    "1C":["I","Cybersecurity","Material cybersecurity risk management, strategy and governance disclosures."],
    "2":["I","Properties","Material physical properties and their character or use."],
    "3":["I","Legal Proceedings","Material pending proceedings and specified related details under the applicable rule."],
    "4":["I","Mine Safety Disclosures","Specified mine safety data for applicable registrants, with exhibit disclosure."],
    "5":["II","Market for Registrant’s Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities","Trading, holders, dividends and issuer repurchases as applicable."],
    "6":["II","Reserved","This number is reserved in the current form."],
    "7":["II","Management’s Discussion and Analysis of Financial Condition and Results of Operations","Management’s account of results, liquidity, capital resources and material trends."],
    "7A":["II","Quantitative and Qualitative Disclosures About Market Risk","Specified information on market risk and sensitivity where applicable."],
    "8":["II","Financial Statements and Supplementary Data","Audited statements, notes, audit opinions and appropriate supplementary information."],
    "9":["II","Changes in and Disagreements with Accountants on Accounting and Financial Disclosure","Relevant changes of auditor and disagreements, including required references."],
    "9A":["II","Controls and Procedures","Disclosure controls and internal control over financial reporting."],
    "9B":["II","Other Information","Information prescribed by the form, including applicable trading-arrangement disclosure."],
    "9C":["II","Disclosure Regarding Foreign Jurisdictions that Prevent Inspections","Specified disclosures under the Holding Foreign Companies Accountable Act for applicable issuers."],
    "10":["III","Directors, Executive Officers and Corporate Governance","Governance, directors, officers and code-of-ethics disclosures as applicable."],
    "11":["III","Executive Compensation","Compensation disclosure under applicable rules."],
    "12":["III","Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters","Ownership, equity compensation arrangements and related information."],
    "13":["III","Certain Relationships and Related Transactions, and Director Independence","Related-person transactions and director independence."],
    "14":["III","Principal Accountant Fees and Services","Specified accountant fees and related preapproval information."],
    "15":["IV","Exhibits and Financial Statement Schedules","Statements, schedules and exhibit index, including certifications and incorporated material."],
    "16":["IV","Form 10-K Summary","Optional summary with required cross-references when supplied."]
  };
  const ordered = ["1","1A","1B","1C","2","3","4","5","6","7","7A","8","9","9A","9B","9C","10","11","12","13","14","15","16"];
  const location = (t,k) => D.map[t][k] ? "Printed p. " + D.map[t][k] : k === "6" ? "Reserved" : "See filing contents";
  labs.items = n => live(n, choose("item","Form 10-K item",ordered.map(k => [k, items[k][0] + " · Item " + k + " · " + items[k][1]])),
    ({item}) => output("<strong>Part " + items[item][0] + " · " + esc(items[item][1]) + "</strong><br>" + esc(items[item][2])) +
      table("Filing locators", ["Issuer","Location"],all.map(t => [filing(t),esc(location(t,item))])) +
      source("Source",methodSource("https://www.sec.gov/files/form10-k.pdf")));
  labs.documentMatrix = n => live(n, choose("basis","Document view", [["items","Major items"],["filings","Filing dates and document size"]]),
    ({basis}) => basis === "filings" ? table("SEC filing indexes", ["Issuer","Fiscal end","Filed","Accession","Primary HTML bytes"],
      all.map(t => [filing(t,true),esc(last(t).end),esc(D.financial[t].issuer.filed),esc(D.financial[t].issuer.accession),
        format(D.supplements.documentBytes[t])]),[4]) +
        source("Source: EDGAR primary-document byte count. Includes inline tags and markup. Separately listed exhibits are excluded.") :
      table("Printed page locators from filing contents", ["Issuer","Business","Risk","MD&A","Statements","Exhibits"],
        all.map(t => [filing(t),...["1","1A","7","8","15"].map(k => esc(location(t,k)))])));
  const cycles = {
    AAPL:[["Design","R&D and product design combine intellectual capital with supplier know-how."],["Production","Assembly partners turn components into finished products and create purchase obligations."],["Delivery","Recognized product revenue follows transfer of control."],["Service","Installed devices support recurring service use and revenue obligations."]],
    XOM:[["Explore","Geology and acreage define the prospect set."],["Develop","Wells and facilities require capital before output."],["Convert","Refining and chemicals change crude and feedstocks into saleable products."],["Deliver","Realizations and margins depend on markets, mix and logistics."]],
    WMT:[["Procure","Merchandise enters inventory and often creates trade payables."],["Distribute","Distribution centers and stores allocate inventory."],["Sell","In-store or fulfilled digital orders generate net sales."],["Replenish","Turnover, shrink and supplier settlement determine cash required."]],
    RCL:[["Book","Deposits are received before departure and create an obligation."],["Prepare","Ship, labour, port and fuel costs support scheduled capacity."],["Sail","Passenger tickets are earned as the voyage occurs."],["Serve","Onboard spending supplements fare revenue."]],
    JPM:[["Fund","Deposits and wholesale funding create different claims."],["Allocate","Loans, liquid assets and trading portfolios use funding and capital."],["Earn","Interest spreads, fees and markets activity generate revenue."],["Absorb","Provisions, capital and liquidity help absorb losses or outflows."]]
  };
  labs.business = n => {
    n.innerHTML = '<div class="operating-transport" role="group" aria-label="Operating cycle playback">' +
      '<button type="button" data-play><span aria-hidden="true">▶</span> <span>Play</span></button>' +
      '<button type="button" data-reset>Reset</button></div><div class="controls">' +
      choose("ticker","Business",all) + slider("stage","Operating stage",0,3,0) + '</div><div data-result></div>';
    const stage = n.querySelector("input"), play = n.querySelector("[data-play]");
    const [playSymbol, playLabel] = play.querySelectorAll("span");
    let timer = null;
    const pause = () => {clearInterval(timer); timer = null; playSymbol.textContent = "▶"; playLabel.textContent = "Play";};
    const draw = () => {
      const t = n.querySelector("select").value, i = Number(stage.value), steps = cycles[t];
      n.querySelector("output").value = (i + 1) + " of " + steps.length;
      n.querySelector("[data-result]").innerHTML = '<ol class="process">' +
        steps.map(([label],k) => '<li' + (k === i ? ' style="background:#f5e6da" aria-current="step"' : '') +
          '>' + esc(label) + '</li>').join("") + '</ol>' + output(esc(steps[i][1])) + source("Source: original conceptual sequence.",filing(t));
    };
    n.addEventListener("input", draw);
    play.addEventListener("click", () => {
      if (timer) {pause(); return;}
      if (Number(stage.value) === 3) {stage.value = 0; draw();}
      playSymbol.textContent = "Ⅱ";
      playLabel.textContent = "Pause";
      timer = setInterval(() => {stage.value = Math.min(3,Number(stage.value)+1); draw(); if (Number(stage.value) === 3) pause();}, 1200);
    });
    n.querySelector("[data-reset]").addEventListener("click", () => {pause(); stage.value = 0; draw();});
    draw();
  };

  const makeLedger = (n, full) => {
    const keys = full ? Object.keys(M.transactions) : ["buyInventory","cashSale","equipment","borrow","buyback","deposit"];
    n.innerHTML = '<div class="controls">' + choose("txn","Transaction",keys.map(k => [k,M.transactions[k][0]])) +
      '<button data-post>Post transaction</button><button data-reset>Reset</button></div><div role="status" class="small" data-status></div><div data-result></div>';
    let state = {...M.opening};
    const draw = () => {
      const t = M.makeTotals(state);
      const statements = [
        ["Balance sheet", "Cash " + format(state.cash) + " · Inventory " + format(state.inventory) + " · Receivables " + format(state.ar) +
         " · Net equipment " + format(state.equipment) + "<br>Debt " + format(state.debt) + " · Advances " + format(state.advance) + " · Equity " + format(t.equity)]
      ];
      if (full) statements.push(["Income statement", "Revenue " + format(state.revenue) + " · Cost of sales " + format(state.cost) +
        " · Other expenses " + format(state.expense) + "<br><strong>Net income " + format(t.earnings) + "</strong>"],
      ["Cash-flow statement","Operating " + format(state.cfo) + " · Investing " + format(state.cfi) + " · Financing " +
        format(state.cff) + "<br><strong>Total change " + format(t.change) + "</strong>"]);
      n.querySelector("[data-result]").innerHTML = output("<strong>Assets $" + format(t.assets) + " = Liabilities $" +
        format(t.liabilities) + " + Equity $" + format(t.equity) + "</strong>") + tiles(statements) +
        source("Source: hypothetical USD ledger. Opening cash: $200. No taxes.");
    };
    n.querySelector("[data-post]").addEventListener("click", () => {
      const id = n.querySelector("select").value;
      const changed = M.post(state,id);
      if (changed) state = changed;
      n.querySelector("[data-status]").textContent = changed ? "Posted: " + M.transactions[id][0] :
        "Posting requires an available balance in cash, inventory, equipment, receivables or advances.";
      draw();
    });
    n.querySelector("[data-reset]").addEventListener("click", () => {
      state = {...M.opening}; n.querySelector("[data-status]").textContent = "Opening balances restored."; draw();
    });
    draw();
  };
  labs.balance = n => makeLedger(n,false);
  labs.ledger = n => makeLedger(n,true);
  labs.income = n => live(n, choose("t","Company",all), ({t}) => {
    const v = values(t);
    let rows;
    if (t === "AAPL") rows = [["Net sales",v.revenue,true],["Cost of sales",-v.cogs],["Gross profit",v.gross,true],
      ["Operating costs",-v.opex],["Other, net",v.other],["Tax",-v.tax],["Net income",v.profit,true]];
    if (t === "XOM") rows = [["Sales",v.revenue,true],["Other income",v.top-v.revenue],["Costs",-v.expenses],
      ["Pretax",v.pretax,true],["Tax",-v.tax],["NCI",v.parentProfit-v.profit],["Parent NI",v.parentProfit,true]];
    if (t === "WMT") rows = [["Net sales",v.sales,true],["Other revenue",v.membership],["Cost of sales",-v.cogs],
      ["Operating costs",-v.opex],["Below operating",v.pretax-v.op],["Tax/NCI",v.parentProfit-v.pretax],["Parent NI",v.parentProfit,true]];
    if (t === "RCL") rows = [["Revenue",v.revenue,true],["Cruise costs",-v.cogs],["SG&A and D&A",v.op-v.revenue+v.cogs],
      ["Below operating",v.pretax-v.op],["Tax/NCI",v.parentProfit-v.pretax],["Parent NI",v.parentProfit,true]];
    if (t === "JPM") rows = [["Net interest",v.nii,true],["Fees and other",v.nir],["Credit provision",-v.credit],
      ["Noninterest exp.",-v.opex],["Tax",-v.tax],["Preferred, etc.",v.parentProfit-v.profit],["Common NI",v.parentProfit,true]];
    return bridge(rows) + source("USD billions. Combined adjustments are calculated from reported subtotals. NCI is noncontrolling interest.",filing(t));
  });
  labs.cash = n => live(n,choose("t","Company",all) +
    choose("mode","Reconciliation",[["total","Change in cash"],["operations","Net income to operating cash"]]) +
    slider("stage","Flow stage",1,4,4),
    ({t,stage,mode}) => {
      if (mode === "operations") {
        const v=values(t), da=v.da, sbc=v.sbc ?? 0, residual=v.cfo-v.profit-da-sbc;
        const adjustments=[["Net income",v.profit,true],["D&A",da],["Isolated SBC",sbc],["Other net adj.",residual]];
        return bridge(adjustments.slice(0,stage)) + output("Reported operating cash <strong>$"+bn(v.cfo)+"bn</strong>") +
          source("Source: indirect-method cash-flow statement. D&A includes depletion for ExxonMobil. The chart isolates stock compensation for Apple and includes it in the residual elsewhere.",filing(t));
      }
      const v = values(t), entries = [["Operations",v.cfo],["Investing",v.cfi],["Financing",v.cff],["Currency",v.fx ?? 0]];
      const running = M.sum(entries.slice(0,stage).map(e => e[1]));
      return bars(entries.slice(0,stage)) + output("<strong>Cumulative cash movement $" + bn(running) + " bn</strong>") +
        source("Source: cash-flow statement. Apple reports no separate currency line in this bridge. Uses each filing’s cash definition.",filing(t));
    });
  labs.depreciation = n => live(n,slider("cost","Asset cost (USD m)",50,250,100,5) + slider("residual","Residual (% of cost)",0,40,10) +
    slider("life","Useful life (years)",5,40,30) + slider("decay","Economic decay (% / year)",1,20,7) +
    slider("age","Inspect year",0,40,10),
    a => {
      const years = [0,5,10,15,20,25,30,35,40];
      const profiles = years.map(y => M.depreciation(a.cost,a.residual,a.life,y,a.decay));
      const now = M.depreciation(a.cost,a.residual,a.life,a.age,a.decay);
      return lineChart([["Accounting","#356e5d","accounting"],["Economic","#a36248","economic"]].map(([name,color,k]) =>
        ({name,color,values:profiles.map(v => v[k])})), years, "Straight-line carrying amount and assumed exponential economic value") +
        output("At year " + a.age + " · <strong>Book $" + format(now.accounting,1) + "m</strong> · Cumulative depreciation $" +
          format(now.cumulative,1) + "m · Assumed economic value $" + format(now.economic,1) + "m") +
        source("Source: hypothetical straight-line allocation and constant proportional economic decay.");
    });
  function selectMix(t) {
    const data = D.supplements.mix[t];
    const v = values(t), denom = t === "XOM" ? v.top : t === "WMT" ? v.sales : v.revenue;
    return bars(data.rows) + details("View values and shares",table("Composition and denominator",
      ["Category","USD billions","Share"],data.rows.map(([label,num]) => [esc(label),bn(num),pct(num/denom)]),[1,2])) +
      source(data.basis + " Denominator $" + bn(denom) + " billion.",filing(t));
  }
  labs.appleMix = n => {n.innerHTML = selectMix("AAPL");};
  labs.mix = n => live(n,choose("t","Issuer",all),({t})=>selectMix(t));
  function allocation(t) {
    const v = values(t);
    return bridge([["CFO",v.cfo,true],["Cash CapEx",-v.capex],["Analytical FCF",v.fcf,true],
      ["Dividends",-v.dividends],["Repurchases",-v.buybacks]]) +
      source("USD billions. The final remainder excludes acquisitions, borrowings and other funding or investing flows.",filing(t));
  }
  labs.appleAllocation = n => live(n,choose("show","Cash analysis",[["bridge","Funding bridge"],["uses","Cash uses"]]),
    ({show})=>show === "bridge" ? allocation("AAPL") :
      bars([["Cash CapEx",values("AAPL").capex],["Cash dividends",values("AAPL").dividends],["Cash repurchases",values("AAPL").buybacks]]) +
      source("Form 10-K cash-flow statement, USD billions.",filing("AAPL")));
  labs.allocation = n => live(n,choose("t","Nonfinancial company",industry),({t})=>allocation(t));
  labs.commodity = n => live(n,slider("shock","Price change (USD / barrel)",-35,35,8) +
    slider("volume","Annual exposure (m barrels)",50,600,250,10) + slider("offset","Downstream offset (%)",0,90,25) +
    slider("tax","Marginal tax and royalty share (%)",0,70,35),
    a => {
      const upstream=a.shock*a.volume, downstream=-upstream*a.offset/100;
      return bridge([["Upstream",upstream,true],["Downstream",downstream],["Tax / royalty",-(upstream+downstream)*a.tax/100]]) +
        source("Source: hypothetical USD billions. Fixed volume with partial downstream offset and linear tax/royalty pass-through.");
    });
  labs.retail = n => live(n,slider("price","Selling price (USD / unit)",6,35,14) +
    slider("cost","Merchandise cost (USD / unit)",4,24,10) + slider("volume","Annual units (thousands)",20,400,150,5) +
    slider("stock","Average stock (thousand units)",5,65,20),
    a => {
      const margin = (a.price-a.cost)/a.price, turns = a.volume/a.stock, gp = (a.price-a.cost)*a.volume;
      return tiles([["Gross margin",pct(margin)],["Inventory turns",format(turns,2) + "×"],
        ["Gross margin return on inventory",format(gp/(a.stock*a.cost),2)+"×"],
        ["Gross profit","$"+format(gp)+" thousand"]]) + source("Source: hypothetical. Both inventory and cost of sales valued at the unit merchandise cost.");
    });
  labs.ship = n => {
    const parts = {
      cabins: ["Cabins", "cabin", "Double occupancy establishes available passenger cruise days. Filling berths supports ticket revenue and increases services such as housekeeping and linen handling. Extra berths can lift measured occupancy above 100%."],
      dining: ["Dining", "dining", "Food and service labour support included meals. Specialty dining and beverage purchases can add onboard revenue under the applicable fare or package terms."],
      propulsion: ["Propulsion", "engine", "Speed, itinerary and vessel efficiency affect fuel demand. Engine maintenance supports availability. Fuel price and hedging terms influence the cash cost of sailing."],
      hull: ["Hull and infrastructure", "hull", "Shipbuilding and major installations require capital expenditure. Depreciation allocates recorded cost across useful lives. Drydock spending and fleet financing create separate cash commitments."]
    };
    const vessel = art + "cruise-vessel.svg";
    n.innerHTML = '<div class="ship-picks" role="group" aria-label="Ship component">' +
      Object.entries(parts).map(([id,[title,icon]]) => '<button type="button" data-ship-part="' + id +
        '" aria-pressed="false" aria-controls="ship-description"><svg viewBox="0 0 128 80" aria-hidden="true">' +
        '<use href="' + art + 'economics.svg#' + icon + '"/></svg><span>' + esc(title) +
        '</span><span class="ship-check" aria-hidden="true">✓</span></button>').join("") +
      '</div><svg class="ship-map" viewBox="0 0 900 302" role="img" aria-labelledby="ship-art-description">' +
      '<title id="ship-art-description"></title><use href="' + vessel + '#vessel"/>' +
      ["hull","propulsion","dining","cabins"].map(id => '<use class="ship-region" data-ship-region="' + id +
        '" href="' + vessel + '#region-' + id + '"/>').join("") +
      '</svg><div id="ship-description" class="output ship-description" aria-live="polite"></div>' +
      source("Source: original conceptual illustration of a modern cruise vessel.",filing("RCL"));
    const buttons = [...n.querySelectorAll("[data-ship-part]")];
    const regions = [...n.querySelectorAll("[data-ship-region]")];
    const description = n.querySelector("#ship-description");
    const selectComponent = id => {
      const [title, , copy] = parts[id];
      buttons.forEach(button => button.setAttribute("aria-pressed", button.dataset.shipPart === id));
      regions.forEach(region => region.toggleAttribute("data-selected", region.dataset.shipRegion === id));
      description.innerHTML = "<strong>" + esc(title) + "</strong>" + esc(copy);
      n.querySelector("title").textContent = "Stylized side elevation of a cruise ship, highlighting " + title.toLowerCase();
    };
    buttons.forEach(button => button.addEventListener("click", () => selectComponent(button.dataset.shipPart)));
    regions.forEach(region => region.addEventListener("click", () => selectComponent(region.dataset.shipRegion)));
    selectComponent("cabins");
  };
  labs.cruise = n => live(n,slider("days","Capacity (thousand lower-berth days)",30,180,95,5) +
    slider("occ","Occupancy (%)",40,125,105) + slider("ticket","Fare (USD / passenger day)",50,390,180,5) +
    slider("on","Onboard spend (USD / passenger day)",10,140,65,5) + slider("variable","Variable cost (USD / passenger day)",45,250,112,1) +
    slider("fuel","Fuel (USD m)",1,12,4) + slider("fixed","Other fixed operating costs (USD m)",2,22,8),
    a => {
      const r = M.cruise(a.days,a.occ,a.ticket,a.on,a.variable,a.fuel,a.fixed);
      return tiles([["Revenue","$"+format(r.sales,2)+"m"],["Operating result","$"+format(r.operating,2)+"m"],
        ["Break-even occupancy",pct(r.breakeven)],["Passenger-days",format(r.people,1)+" thousand"]]) +
        source("Source: hypothetical fixed departure schedule. Fuel is fixed within each scenario.");
    });
  labs.bank = n => live(n,slider("loans","Loans (USD bn)",30,180,100,5) + slider("loanRate","Loan rate (%)",1,12,6,.1) +
    slider("depositRate","Deposit rate (%)",0,10,3,.1) + slider("provision","Credit provision (% of loans)",0,12,1,.1),
    a => {
      const interest = a.loans*a.loanRate/100, funding = .9*a.loans*a.depositRate/100;
      return output("<strong>Net interest income $" + format(interest-funding,2) + "bn</strong> · After expected credit provision $" +
        format(interest-funding-a.loans*a.provision/100,2) + "bn") +
        source("Source: hypothetical. Deposits fund 90% of loans. Values exclude fees, operating expense and other assets.");
    });
  labs.cet1 = n => live(n,choose("approach","Starting RWA",[["rwaStandard","Standardized"],["rwaAdvanced","Advanced"]]) +
    slider("loss","Capital absorbed (USD bn)",0,95,10) + slider("migration","Incremental RWA (USD bn)",-250,400,75,5),
    a => {
      const b = D.supplements.bank, rwa = b[a.approach];
      return output("Reported-input baseline <strong>" + pct(M.cet1(b.cet1,rwa,0,0)) + "</strong> · Hypothetical post-shock CET1 <strong>" +
        pct(M.cet1(b.cet1,rwa,a.loss*1000,a.migration*1000)) + "</strong>") +
        source("Source: JPMorgan Form 10-K capital data as starting values. Shocks are independently assumed.",filing("JPM"));
    });

  window.TENKExplore = {labs, all, industry, D, M, named, colours, values, last, format, bn, pct, esc, filing,
    choose, slider, source, output, live, table, details, tiles, bars, lineChart, link};
})();
