(() => {
  "use strict";
  const {labs,all,industry,D,M,named,colours,values,last,format,bn,pct,esc,filing,choose,slider,
    source,output,live,table,details,tiles,bars,lineChart,link} = window.TENKExplore;

  labs.compare = n => live(n,choose("metric","Comparison",[
    ["revenue","Sales or net revenue basis"],["assets","Asset scale (logarithmic view)"],["liabilities","Liabilities"],["equity","Total book equity"],
    ["profit","Consolidated net income"],["financing","Financing as a share of assets"],["headcount","Employment, as disclosed"]]),
    ({metric}) => {
      if (metric === "financing") return table("Common-size financing at each selected fiscal end",
        ["Issuer","Liabilities","Permanent equity","Redeemable interest"],all.map(t => {
          const v = values(t);
          return [filing(t),pct(v.liabilities/v.assets),pct(v.equity/v.assets),pct((v.mezz ?? 0)/v.assets)];
        }),[1,2,3]) + source("Source: selected balance sheets. Walmart liabilities derive from the separately classified equity and redeemable interest.");
      if (metric === "headcount") return table("Disclosed workforce scope",["Issuer","Count","Definition"],
        all.map(t => [filing(t),format(D.supplements.headcount[t]?.[0]),
          esc(D.supplements.headcount[t]?.[1] ?? "Uncompiled in this table")]),[1]);
      if (metric === "assets") {
        const base = 10, rows = all.map(t => [named[t]+" · $"+bn(values(t).assets)+"bn",Math.log10(values(t).assets/1000/base)]);
        return bars(rows,n=>format(n,2)) + source("Lengths show log₁₀(assets in USD billions / 10). Dollar values are shown beside each issuer.");
      }
      const rows = all.map(t => [named[t] + " · " + last(t).end,values(t)[metric]]);
      return bars(rows,bn,all.map(t=>colours[t])) + source("USD billions. JPM is reported net revenue. XOM is sales and other operating revenue. Other issuers use the corresponding consolidated top line.",
        all.map(t=>filing(t)).join(" · "));
    });

  labs.returns = n => live(n,choose("m","Profitability basis",[["operatingMargin","Operating margin"],["roa","Return on average assets"],["roe","Parent ROE or reported bank ROE"]]),
    ({m}) => table("Selected fiscal periods",["Issuer","Fiscal end","Measure"],all.map(t=>{
      const v=values(t), result=m==="roe" && t==="JPM" ? D.supplements.bank.reportedRoe/100 : v[m];
      return [filing(t),last(t).end,pct(result)];
    }),[2]) + source("Author calculations use two-point average assets or parent equity. JPM reports common ROE. Operating income margin is shown where the statement supplies a compatible subtotal."));
  labs.dupont = n => live(n,choose("t","Nonfinancial company",industry),({t})=>{
    const a = M.dupont(values(t));
    return tiles([["Parent margin",pct(a.margin)],["Revenue / average assets",format(a.turnover,3)+"×"],
      ["Average assets / parent equity",format(a.leverage,3)+"×"],["Reconciled parent ROE",pct(a.roe)]]) +
      source("Source: author’s calculations from reported parent earnings, average parent equity and average total assets. Multiplication uses unrounded inputs.",filing(t));
  });
  labs.working = n => live(n,choose("issuer","Operating model",[["WMT","Walmart merchandise"],["RCL","Royal Caribbean deposits"]]),
    ({issuer})=>{
      const v=values(issuer), p=values(issuer,2), days=(Date.parse(last(issuer).end)-Date.parse(last(issuer,2).end))/86400000;
      const ca = v.ca, cl = v.cl;
      if (issuer === "RCL") return tiles([["Current assets","$"+bn(ca)+"bn"],["Current liabilities","$"+bn(cl)+"bn"],
        ["Customer deposits","$"+bn(v.contract)+"bn"],["Net working capital","$"+bn(ca-cl)+"bn"]]) +
        source("Source: balance sheet. Cruise operating costs do not provide a merchandise-purchases denominator for conversion days.",filing(issuer));
      const inv=days*(v.inventory+p.inventory)/(2*v.cogs), ar=days*(v.receivables+p.receivables)/(2*v.sales),
        ap=days*(v.payables+p.payables)/(2*v.cogs);
      return tiles([["Inventory",format(inv,1)+" days"],["Receivables",format(ar,1)+" days"],
        ["Payables proxy",format(ap,1)+" days"],["Cash conversion proxy",format(inv+ar-ap,1)+" days"],
        ["Net working capital","$"+bn(ca-cl)+"bn"]]) +
        source("Source: two-point means, with fiscal-period days. Uses net sales for receivables and cost of sales for inventory and the purchases proxy.",filing(issuer));
    });
  labs.debt = n => live(n,choose("t","Maturity schedule",Object.keys(D.supplements.debt)),
    ({t})=>{
      const a=D.supplements.debt[t];
      return bars(a.rows) + output("Total across displayed buckets <strong>$" + bn(M.sum(a.rows.map(e=>e[1]))) + " billion</strong>") +
        source(a.basis,filing(t));
    });
  labs.history = n => {
    const names = {revenue:"Sales or net revenue", profit:"Consolidated net income", assets:"Total assets", equity:"Total equity",
      cfo:"Operating cash flow", capex:"Cash PP&E additions", operatingMargin:"Operating margin", roa:"Return on average assets",
      apcd:"Available passenger cruise days", occupancy:"Cruise occupancy"};
    n.innerHTML='<div class="controls">'+choose("t","Company",all)+choose("metric","Measure",Object.entries(names))+
      choose("mode","Mode",[["absolute","Reported / calculated units"],["indexed","Indexed, first positive value = 100"]])+
      slider("cursor","Inspect fiscal period",0,4,4)+'</div><div data-chart></div><div data-point aria-live="polite"></div><div data-series></div>';
    const controls=n.querySelector(".controls"), input=n.querySelector("input"), chart=n.querySelector("[data-chart]");
    let series=[], periods=[], currentMetric, currentTicker, indexed;
    const updatePoint=()=>{
      const i=Number(input.value), current=periods[i], val=series[i];
      n.querySelector("output").value=current.end;
      const cursor=chart.querySelector(".cursor");
      if (cursor) {const x=68+i*(625-68)/4; cursor.setAttribute("d","M"+x+" 18V202"); cursor.setAttribute("visibility","visible");}
      const raw=last(currentTicker,5-i).values[currentMetric];
      const actual=current.values[currentMetric] ?? raw;
      const master=current.filings[currentMetric] ?? D.financial[currentTicker].issuer.sec_url;
      const text=Number.isFinite(val) ? "<strong>"+format(val,indexed || Math.abs(val)<4000 ? 1 : 0)+"</strong>" :
        "No eligible value in this view";
      n.querySelector("[data-point]").innerHTML=output(current.end+" · "+text+
        (indexed && Number.isFinite(actual) ? " · observed "+format(actual,["operatingMargin","roa"].includes(currentMetric)?4:0) : "")+
        " · "+link(master,current.source[currentMetric] ?? "filing / derived measure"));
    };
    const draw=()=>{
      const settings=Object.fromEntries([...controls.querySelectorAll("select")].map(s=>[s.name,s.value]));
      currentMetric=settings.metric; currentTicker=settings.t; indexed=settings.mode==="indexed";
      periods=D.financial[settings.t].periods;
      const special={apcd:D.supplements.cruise.apcd,occupancy:D.supplements.cruise.occupancy};
      const percent=["operatingMargin","roa"].includes(currentMetric);
      const ordinary=periods.map(p=>p.values[currentMetric]);
      const raw=settings.t==="RCL" && special[currentMetric] ? special[currentMetric] : ordinary;
      const base=raw.find(v=>Number.isFinite(v) && v>0);
      const baseIndex=raw.indexOf(base);
      series=raw.map((v,i)=>!Number.isFinite(v) || (indexed && (i<baseIndex || !base)) ? null :
        indexed ? v/base*100 : percent ? v*100 : currentMetric==="apcd" ? v/1e6 : currentMetric==="occupancy" ? v : v/1000);
      const unit=indexed ? "Index" : percent || currentMetric==="occupancy" ? "Percent" :
        currentMetric==="apcd" ? "Million available passenger cruise days" : "USD billions";
      chart.innerHTML=lineChart([{name:names[currentMetric],color:colours[settings.t],values:series}],
        periods.map(p=>p.end.slice(0,4)),names[currentMetric]+" in "+unit);
      const nonNull=series.map((v,i)=>[v,i]).filter(([v])=>Number.isFinite(v));
      const first=nonNull[0], end=nonNull.at(-1);
      const cagr=first&&end&&end[1]>first[1]&&series[0]>0&&end[0]>0&&first[1]===0&&end[1]===4&&!percent&&currentMetric!=="occupancy" ?
        (end[0]/first[0])**(1/(end[1]-first[1]))-1 : null;
      n.querySelector("[data-series]").innerHTML=details("View fiscal observations",table(unit,["Fiscal end","Value"],
        periods.map((p,i)=>[esc(p.end),format(series[i],1)]),[1])) +
        source(unit+". "+(cagr===null ? "CAGR not shown for this selection." : "Endpoint CAGR "+pct(cagr)+".")+
          (currentMetric==="capex"&&settings.t==="JPM" ? " Bank capital spending is outside the selected cash-flow row scope." : ""),filing(settings.t));
      updatePoint();
    };
    n.addEventListener("input",e=>{if(e.target===input) updatePoint(); else draw();});
    chart.addEventListener("pointermove",e=>{
      const svg=chart.querySelector("svg");if(!svg)return;
      const point=svg.createSVGPoint();point.x=e.clientX;point.y=e.clientY;
      const x=point.matrixTransform(svg.getScreenCTM().inverse()).x;
      input.value=Math.max(0,Math.min(4,Math.round((x-68)*4/(625-68)))); updatePoint();
    });
    draw();
  };
  const risk = {
    "Demand and macroeconomy":["Consumer upgrade and service demand","Energy demand and commodity cycles","Household spending, wage and mix pressure","Discretionary travel and bookings","Credit demand, market activity and macro deterioration"],
    "Operations and supply":["Manufacturing concentration and component supply","Plant downtime, project execution and transport","Supplier, inventory and network disruption","Port access, weather, vessel outages and fuel","Service or technology interruption and third-party dependencies"],
    "Financial and market":["Currency translation and securities exposure","Commodity prices, currency and financing","Exchange rates and cash commitments","Fuel, exchange rates, interest and refinancing","Loan losses, trading and funding repricing"],
    "Law, regulation and environment":["Competition scrutiny, trade and product regulation","Climate policy, environmental claims and permits","Consumer, competition, labour and data rules","Maritime, environmental and port rules","Capital rules, resolution, enforcement and litigation"],
    "Cyber and information":["Device, platform and supplier security","Industrial and corporate systems risks","E-commerce, payment and customer data risks","Guest systems, vessel and shore operations","Payments, trading, client data and operational resilience"]
  };
  labs.risk = n => live(n,choose("channel","Analytical risk category",Object.keys(risk)),
    ({channel}) => table(channel,["Issuer","Operating or financial channel"],all.map((t,i)=>[filing(t),esc(risk[channel][i])])) +
      source("Source: author’s qualitative classification of Items 1A, 1C and related disclosures. No scores or probabilities are assigned."));
  const narrative = {
    AAPL:["Products and Services","Management attributes much of sales growth to higher iPhone, Services and Mac sales across several regions. It also discusses tariffs, compute commitments and changes in the tax base.","The earnings bridge separates mix, operating expenses and tax effects. Read alongside commitments to manufacturers and service providers.","iPhone net sales increased during 2026 compared to 2025 primarily due to higher net sales of Pro models."],
    XOM:["Prices, volumes and portfolio","Management separates commodity realizations, production volumes, structural savings and portfolio changes across major segments.","Commissioning or acquiring a project can raise production even if falling commodity prices reduce operating revenue.",""],
    WMT:["Comparable sales and mix","The discussion of Walmart U.S. distinguishes segment net sales from comparable-sales growth and describes the influence of digital commerce.","Units, transaction volumes, mix, fulfilment and currency can change consolidated revenue and operating margin through different channels.",""],
    RCL:["Capacity and operating yield","Management describes greater capacity and stronger pricing or onboard spending alongside higher operating costs and lower interest expense.","Read ticket and onboard growth alongside APCD and occupancy. A rise in passengers is a different margin mechanism from yield on existing capacity.",""],
    JPM:["Reported versus managed","Management attributes higher net interest income partly to Markets and higher revolving card balances, with offsets. The previous year included an unusually large Visa-related gain.","The GAAP comparison keeps the interest and noninterest revenue basis constant. Provisioning and the prior gain matter to earnings persistence.","JPMorganChase reported net income of $57.0 billion for 2025"]
  };
  labs.narrative = n => live(n,choose("t","Company",all),({t})=>{
    const [title,management,reading,quote]=narrative[t], v=values(t), p=values(t,2);
    return tiles([["Statement observation","Revenue basis $" + bn(v.revenue) + "bn (" + pct(v.revenue/p.revenue-1) +
      " year over year). Net income $" + bn(v.profit) + "bn."],["Item 7 · "+title,esc(management)],
      ["Interpretation",esc(reading)]]) +
      (quote ? '<blockquote class="verbatim"><p><strong>'+t+' · Item 7 · Verbatim excerpt</strong></p><p>“'+esc(quote)+
        (t==="JPM" ? " […]" : "") +'”</p><footer>'+filing(t)+'</footer></blockquote>' : "") +
      source("Sources: comparative statement amounts and author’s paraphrase of management’s Item 7.",filing(t));
  });
  const shocks = {
    AAPL:["USD strength (percentage points)","Unhedged foreign sales per point", x=>[-3.2*x,.04*x*x],"Assume $3.2m per point at baseline, with a $0.04m per point squared partial offset."],
    XOM:["Crude price (USD / barrel)","Upstream sensitivity with conversion offset", x=>[180*x,-.65*x*x],"Assume a $180m net linear exposure per dollar and a $0.65m quadratic offset."],
    WMT:["Merchandise gross margin (tenths of a point)","Gross-margin movement", x=>[706.413*x,-3.2*x*x],"Apply each tenth of a percentage point to $706.413bn of sales, with $3.2m of cost response per shock squared."],
    RCL:["Occupancy movement (percentage points)","Ticket contribution versus fuel and interest", x=>[38*x,-12-.2*x*x],"Assume $38m per occupancy point plus $12m fuel and financing cost and a $0.2m curved cost per point squared."],
    JPM:["Funding rate move (basis points)","Repricing and credit response",x=>[-18*x,-.08*x*x],"Assume $18m funding cost per basis point and a $0.08m convex credit cost per basis point squared."]
  };
  const reportedShocks = {
    AAPL:"Item 7A, printed p. 30. Apple estimated one-day 95% foreign-currency derivative value at risk of $560 million. The model excluded the underlying currency positions. A separate 100 bp rate increase reduced theoretical portfolio fair value by $2.608 billion.",
    XOM:"Items 7 and 7A, printed pp. 62–63. A $1 Brent move was estimated to affect 2026 Upstream annual after-tax earnings by approximately $700 million, including equity-company earnings and excluding derivatives.",
    WMT:"Item 7A, printed p. 46. Walmart estimated that a 100 bp market-rate change would alter annual interest costs by about $0.1 billion, with swaps and commercial paper included in the variable rate exposure.",
    RCL:"Item 7A, printed pp. 51–52. A 10% higher average fuel price was estimated to add $55 million to forecast 2026 fuel costs after hedges. A one percentage point rate increase added approximately $12 million to forecast interest expense under the stated assumptions.",
    JPM:"Item 7 market risk, printed pp. 140–141. In the company’s 12-month earnings-at-risk scenarios, a +100 bp parallel shift increased the modeled baseline by $2.1 billion. A −100 bp parallel shift decreased it by $2.4 billion."
  };
  labs.sensitivity = n => live(n,choose("t","Economic exposure",all)+slider("x","Shock in selected units",-20,20,5),({t,x})=>{
    const [axis,title,calc,comment]=shocks[t], [linear,remainder]=calc(x);
    return output(esc(axis)+": <strong>"+x+"</strong> · "+esc(title)+" · Combined <strong>$"+format(linear+remainder,1)+"m</strong>") +
      bars([["First-order effect",linear],["Additional model effect",remainder]],v=>format(v,1)+"m") +
      source(comment+" Hypothetical scenario.") +
      '<div class="note"><strong>Company-disclosed scenario.</strong> ' + esc(reportedShocks[t]) + " " + filing(t) + "</div>";
  });
  labs.accrual = n => live(n,choose("t","Industrial company",industry),({t})=>{
    const v=values(t);
    return tiles([["Consolidated net income","$"+bn(v.profit)+"bn"],["Cash from operations","$"+bn(v.cfo)+"bn"],
      ["Income less operating cash","$"+bn(v.accruals)+"bn"]])+source("Source: reported net income and operating cash. This difference includes all indirect-method adjustments.",filing(t));
  });
  labs.dcf = n => live(n,slider("base","Starting FCFF (USD bn)",1,50,10)+slider("growth","Years 1–5 growth (%)",-10,25,6)+
    slider("rate","WACC (%)",3,20,9,.5)+slider("tail","Perpetual growth (%)",-2,8,2,.5),
    a=>{
      const project=(r,g)=>M.dcf(a.base,a.growth/100,r/100,g/100);
      const central=project(a.rate,a.tail);
      const range=[-2,-1,0,1,2];
      const grid=range.map(dr=>[format(a.rate+dr,1)+"%",...range.map(dg=>{
        const v=project(a.rate+dr,a.tail+dg);
        return v ? format(v.value,1) : "—";
      })]);
      return output(central?"Enterprise value <strong>$"+format(central.value,1)+"bn</strong> · PV of years 1–5 $"+format(central.pv,1)+
        "bn · Terminal share "+pct(central.terminal/central.value):"Set WACC above perpetual growth to calculate a finite terminal value.") +
        table("Enterprise value in USD billions",["WACC ↓ / Growth →",...range.map(dg=>format(a.tail+dg,1)+"%")],grid,[1,2,3,4,5]) +
        source("Source: hypothetical five-year industrial FCFF model. Invalid discount-rate and perpetual-growth combinations are marked with a dash.");
    });
  labs.text = n => live(n,choose("category","Text measure",[["tone","Net tone"],["positive","Positive"],["negative","Negative"],["uncertainty","Uncertainty"],["litigious","Litigious"]]),
    ({category})=>{
      const scopes=["Business","Risk Factors","MD&A"];
      const heatRows=all.map(t=>[filing(t),...scopes.map(s=>{
        const r=D.text.find(x=>x.ticker===t&&x.scope===s), v=category==="tone"?r.tone:r[category]/r.tokens;
        const base=v<0?"168,99,74":"67,135,106";
        return '<span style="background:rgba('+base+','+Math.min(.49,.09+13*Math.abs(v))+');padding:.15rem .35rem;border-radius:.2rem" title="'+
          esc(format(r.tokens)+" tokens. PDF "+r.pages)+'">'+pct(v,2)+'</span><br><small>'+format(r.tokens)+' tokens</small>';
      })]);
      return table("Share of retained words in selected filing windows",["Issuer",...scopes],heatRows,[1,2,3]) +
        details("View source windows and category counts",table("Dictionary matches",["Issuer and scope","PDF location","Tokens","Positive","Negative","Uncertainty","Litigious"],
        D.text.map(r=>[esc(r.ticker+" · "+r.scope),link(r.rendering,r.pages),...["tokens","positive","negative","uncertainty","litigious"].map(k=>format(r[k]))]),[2,3,4,5,6])) +
        source("Source: 15 filing samples and the Loughran–McDonald March 2026 dictionary. Signed tone uses (positive − negative) / tokens.",
          link("https://sraf.nd.edu/loughranmcdonald-master-dictionary/","Dictionary source"));
    });
  labs.entropy = n => live(n,slider("p","Positive share (%)",0,100,20)+slider("q","Negative share (%)",0,100,30),
    ({p,q})=>{
      const h=M.entropy(p/100,q/100);
      return h===null ? output("Reduce one category so positive and negative shares sum to at most 100%.") :
        bars([["Positive",p],["Negative",q],["Neutral",100-p-q]],n=>format(n)+"%")+
        output("Entropy <strong>"+format(h,3)+" bits</strong> · Theoretical maximum "+format(Math.log2(3),3)+" bits")+
        source("Source: hypothetical three-category distribution. Empty categories contribute zero.");
    });
  const synth={
    "Cash timing":["Device payments and deferred bundled services","Lifting and selling after long development investment","Sales receipts may precede paying merchandise vendors","Advances precede delivery of voyages","Deposits fund loans and securities across maturities"],
    "Capital intensity":["Research, supplier capacity and controlled infrastructure","Upstream reserves, facilities and long capital cycles","Stores, logistics, technology and inventory","Ship construction, drydocks and port investment","Regulatory capital, liquidity and technology"],
    "Operating risk":["Product mix, sourcing and platform regulation","Commodity realizations, reserve estimates and project costs","Stock availability, price competition and fulfilment","Occupancy, fuel, seasonality and refinancing","Credit, rates, market and operational risk"],
    "Measurement":"Research expense and service revenue allocation|Reserve assumptions and depletion|Cost of inventory and merchandise shrink|Ship useful life and advance revenue|Expected credit losses and fair value".split("|")
  };
  labs.synthesis = n => live(n,choose("concept","Comparative concept",Object.keys(synth)),
    ({concept})=>table(concept,["Issuer","Economic mechanism"],all.map((t,i)=>[filing(t),esc(synth[concept][i])])));

  document.querySelectorAll("[data-widget]").forEach(section => {
    labs[section.dataset.widget](section.querySelector(".workspace"));
  });

  if(window.renderMathInElement) window.renderMathInElement(document.querySelector("article"), {
    delimiters:[{left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false}],
    throwOnError:false
  });

  const dialog=document.querySelector("#source-lightbox");
  let previousButton;
  document.querySelectorAll("[data-enlarge]").forEach(button=>button.addEventListener("click",()=>{
    previousButton=button;
    dialog.querySelector("img").src=button.dataset.enlarge;
    dialog.querySelector("img").alt=button.querySelector("img").alt;
    dialog.querySelector("strong").textContent=button.dataset.caption;
    dialog.showModal();
  }));
  dialog.addEventListener("close",()=>previousButton?.focus());

  const nav=document.querySelector(".toc"), tocDetails=document.querySelector("#contents");
  const mobile=matchMedia("(max-width: 990px)");
  const responsive=()=>{
    tocDetails.open=!mobile.matches;
    tocDetails.querySelector("summary").tabIndex=mobile.matches?0:-1;
  };
  mobile.addEventListener("change",responsive); responsive();
  const tocLinks=[...nav.querySelectorAll("a[href^='#']")];
  const targets=tocLinks.map(a=>document.getElementById(a.hash.slice(1)));
  let active=null, chapterLink=null, pending=false;
  const current=()=>{
    pending=false;
    let i=-1;
    for(let k=0;k<targets.length;k++){
      if(targets[k].getBoundingClientRect().top <= (mobile.matches?95:125)) i=k;
      else break;
    }
    const link=tocLinks[i]??null;
    if(link===active)return;
    active?.removeAttribute("aria-current");
    active?.closest(".toc-group").removeAttribute("data-active");
    chapterLink?.removeAttribute("data-current-chapter");
    active=link;
    if(!active)return;
    active.setAttribute("aria-current","location");
    const chapter=targets[i].closest(".chapter");
    chapterLink=tocLinks.find(entry=>entry.hash==="#"+chapter.id);
    if(chapterLink!==active)chapterLink.setAttribute("data-current-chapter","");
    const group=active.closest(".toc-group");
    group.setAttribute("data-active","");
    group.open=true;
    if(!mobile.matches){
      const a=active.getBoundingClientRect(), b=nav.getBoundingClientRect();
      if(a.top<b.top||a.bottom>b.bottom)nav.scrollTop+=a.top-b.top-b.height/3;
    }
  };
  const schedule=()=>{if(!pending){pending=true;requestAnimationFrame(current);}};
  document.addEventListener("scroll",schedule,{passive:true});
  window.addEventListener("resize",schedule);
  nav.addEventListener("click",e=>{if(e.target.closest("a")&&mobile.matches)tocDetails.open=false;});
  schedule();
})();
