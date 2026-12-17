/* Pure financial models shared by site controls and numerical tests. */
(function (exportTo) {
  "use strict";
  const opening = Object.freeze({cash:200, inventory:90, ar:0, equipment:110, debt:100, advance:0,
    revenue:0, cost:0, expense:0, shares:0, cfo:0, cfi:0, cff:0});
  const sum = numbers => numbers.reduce((acc, value) => acc + value, 0);
  const makeTotals = state => {
    const earnings = state.revenue - state.cost - state.expense;
    const assets = state.cash + state.inventory + state.ar + state.equipment;
    const liabilities = state.debt + state.advance;
    const equity = 300 + earnings - state.shares;
    return {earnings, assets, liabilities, equity, change: state.cfo + state.cfi + state.cff};
  };
  const transactions = {
    buyInventory: ["Buy inventory for $60", {cash:-60, inventory:60, cfo:-60}],
    cashSale: ["Cash sale for $75 with $30 cost", {cash:75, inventory:-30, revenue:75, cost:30, cfo:75}],
    creditSale: ["Credit sale for $75 with $30 cost", {ar:75, inventory:-30, revenue:75, cost:30}],
    collect: ["Collect a $75 receivable", {ar:-75, cash:75, cfo:75}],
    equipment: ["Buy equipment for $120", {cash:-120, equipment:120, cfi:-120}],
    depreciation: ["Record $15 depreciation", {equipment:-15, expense:15}],
    borrow: ["Issue $100 debt", {cash:100, debt:100, cff:100}],
    interest: ["Pay $10 interest", {cash:-10, expense:10, cfo:-10}],
    buyback: ["Repurchase $45 shares", {cash:-45, shares:45, cff:-45}],
    deposit: ["Collect a $50 customer advance", {cash:50, advance:50, cfo:50}],
    deliver: ["Fulfil a $50 service advance", {advance:-50, revenue:50}]
  };
  function post(state, id) {
    const change = transactions[id]?.[1];
    if (!change) return null;
    const next = {...state};
    Object.entries(change).forEach(([key, delta]) => next[key] += delta);
    if (["cash","inventory","ar","equipment","debt","advance"].some(key => next[key] < 0)) return null;
    return next;
  }
  function depreciation(cost, residualPercent, life, time, decayPercent) {
    const residual = cost * residualPercent / 100;
    const accounting = (cost - residual) / life * Math.min(time, life);
    return {accounting: cost - accounting, cumulative: accounting,
      economic: cost * (1 - decayPercent / 100) ** time};
  }
  function dcf(base, nearGrowth, discount, terminalGrowth, years = 5) {
    if (!(discount > terminalGrowth) || discount <= -1) return null;
    let pv = 0;
    let flow = base;
    for (let t = 1; t <= years; t++) {
      flow *= 1 + nearGrowth;
      pv += flow / (1 + discount) ** t;
    }
    const terminal = flow * (1 + terminalGrowth) / (discount - terminalGrowth) / (1 + discount) ** years;
    return {pv, terminal, value: pv + terminal};
  }
  function entropy(positive, negative) {
    if (positive < 0 || negative < 0 || positive + negative > 1 + Number.EPSILON) return null;
    return -sum([positive, negative, Math.max(0, 1-positive-negative)].map(p => p ? p*Math.log2(p) : 0));
  }
  function dupont(v) {
    if (!v.revenue || !v.avgAssets || !(v.avgParentEquity > 0)) return null;
    const margin = v.parentProfit / v.revenue;
    const turnover = v.revenue / v.avgAssets;
    const leverage = v.avgAssets / v.avgParentEquity;
    return {margin, turnover, leverage, roe: margin*turnover*leverage};
  }
  function cruise(days, occupancy, tickets, onboard, variable, fuel, fixed) {
    const people = days * occupancy / 100;
    const sales = people*(tickets+onboard)/1000;
    const cost = people*variable/1000+fuel+fixed;
    const spread = tickets+onboard-variable;
    return {people, sales, cost, operating: sales-cost,
      breakeven: spread > 0 ? 1000*(fuel+fixed)/(days*spread) : null};
  }
  function cet1(capital, rwa, losses, migration) {
    if (rwa + migration <= 0) return null;
    return (capital - losses) / (rwa + migration);
  }
  exportTo.TENKModels = {opening, transactions, sum, makeTotals, post, depreciation, dcf, entropy, dupont, cruise, cet1};
})(typeof window === "undefined" ? module.exports : window);
