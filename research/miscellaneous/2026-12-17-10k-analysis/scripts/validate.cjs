/* Independent checks of filing arithmetic and interactive model boundaries. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const {TENKModels: m} = require("./models.js");
const project = path.resolve(__dirname,"..");
const read = file => JSON.parse(fs.readFileSync(path.join(project,file),"utf8"));
const set = read("data/processed/financial.json");
const documents = read("data/metadata/documents.json");
const text = read("data/processed/text-measures.json");
const close = (a,b,tolerance=0.000001) => {
  assert.ok(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=tolerance,a+" vs "+b);
};
const examples = {
  AAPL:[478834,132175,404548,112093,145097,9041],
  XOM:[323905,29764,448980,266626,51970,28358],
  WMT:[713163,22270,284668,105887,41565,26642],
  RCL:[17935,4291,41619,10245,6465,5229],
  JPM:[182447,57048,4424900,362438,-147782,undefined],
};
const supplements=read("data/metadata/supplemental.json");
for(const [t,s] of Object.entries(set)){
  const rows=s.periods,current=rows.at(-1).values;
  assert.equal(rows.length,5);
  assert.deepEqual(["revenue","profit","assets","equity","cfo","capex"].map(k=>current[k]),examples[t]);
  for(const period of rows){
    const x=period.values;
    close(x.assets,x.liabilities+x.equity+(x.mezz??0),1);
    assert.ok(Number.isFinite(x.revenue)&&Number.isFinite(x.profit)&&Number.isFinite(x.cfo));
    if(t!=="JPM"){close(x.fcf,x.cfo-x.capex);close(x.accruals,x.profit-x.cfo);}
  }
  if(current.delta!==undefined)close(current.delta,current.cfo+current.cfi+current.cff+(current.fx??0),1);
  close(current.profit,current.pretax-current.tax,1);
  if(t!=="JPM")close(current.roe,m.dupont(current).roe);
  const totalMix=supplements.mix[t].rows.reduce((sum,r)=>sum+r[1],0);
  close(totalMix,t==="WMT"?current.sales:t==="XOM"?current.top:current.revenue,1);
}
close(set.AAPL.periods.at(-1).values.gross,478834-245232);
close(set.WMT.periods.at(-1).values.op,713163-535395-147943);
close(set.RCL.periods.at(-1).values.op,17935-9083-2223-1718,1);
close(set.JPM.periods.at(-1).values.nii,193341-97898);
close(m.cet1(supplements.bank.cet1,supplements.bank.rwaStandard,0,0),0.146,0.0005);
close(m.cet1(supplements.bank.cet1,supplements.bank.rwaAdvanced,0,0),0.141,0.0005);
for(const company of documents){
  assert.equal(company.form,"10-K");
  for(const asset of company.assets){
    const bytes=fs.readFileSync(path.join(project,asset.local));
    assert.equal(crypto.createHash("sha256").update(bytes).digest("hex"),asset.sha256);
  }
}
assert.equal(text.length,15);
for(const row of text){
  assert.ok(row.tokens>250);
  assert.ok(row.positive+row.negative<=row.tokens);
  close(row.tone,(row.positive-row.negative)/row.tokens);
}
for(const t of Object.keys(m.transactions)){
  const seeded=m.post(m.post(m.post(m.opening,"borrow"),"creditSale"),"deposit");
  const next=m.post(seeded,t);
  assert.ok(next,t);
  const totals=m.makeTotals(next);
  close(totals.assets,totals.liabilities+totals.equity);
  close(next.cash-m.opening.cash,totals.change);
}
assert.equal(m.post(m.opening,"deliver"),null);
assert.equal(m.post(m.opening,"collect"),null);
const twice=m.post(m.post(m.opening,"cashSale"),"cashSale");
assert.equal(m.post(m.post(twice,"cashSale"),"cashSale"),null);
assert.equal(m.dcf(100,.05,.03,.03),null);
close(m.dcf(10,0,.10,0).value,100);
close(m.entropy(1/3,1/3),Math.log2(3));
close(m.entropy(0,0),0);
assert.equal(m.entropy(.7,.4),null);
const cruise=m.cruise(100,100,200,70,100,3,7);
close(cruise.sales,27);close(cruise.operating,7);
assert.equal(m.cruise(100,100,100,20,130,3,7).breakeven,null);
close(m.depreciation(100,10,30,10,5).accounting,70);
close(m.depreciation(100,10,30,40,5).accounting,10);
const page=fs.readFileSync(path.join(project,"..",path.basename(project)+".html"),"utf8");
const ids=[...page.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(new Set(ids).size,ids.length);
let local=0;
for(const matches of page.matchAll(/\b(?:href|src)="([^"]+)"/g)){
  const url=matches[1];
  if(url.startsWith("https:"))continue;
  if(url.startsWith("#"))assert.ok(ids.includes(url.slice(1)),url);
  else assert.ok(fs.existsSync(path.join(project,"..",url.split("#")[0])),url);
  local++;
}
console.log("Filing benchmarks and identities, five-year coverage, archive hashes, text rates, model tests and "+local+" local references passed.");
