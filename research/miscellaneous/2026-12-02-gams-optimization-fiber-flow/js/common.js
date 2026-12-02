export const root = new URL("../", import.meta.url);
export const asset = path => new URL(path, root).href;
export const $ = (sel, scope = document) => scope.querySelector(sel);
export const $$ = (sel, scope = document) => [...scope.querySelectorAll(sel)];
export const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
export const fmt = (n, digits = 0) => Number(n).toLocaleString("en-CA", {minimumFractionDigits: digits, maximumFractionDigits: digits});
export const money = (n, digits = 1) => "C$" + fmt(n / 1e6, digits) + "M";
export const odmt = n => fmt(n) + " ODMT";
export const pct = n => fmt(n * 100, 1) + "%";
export const fibres = {chips: "Softwood chips", fines: "Sawdust & shavings", bark: "Bark & hog fuel"};
export const provinces = {BC: "British Columbia", ON: "Ontario"};
export const colors = {chips: "#32816d", fines: "#96622e", bark: "#745884"};
export const svg = (name, attrs = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, val] of Object.entries(attrs)) node.setAttribute(key, val);
  return node;
};
export const table = (head, rows) => '<div class="table-wrap" tabindex="0"><table><thead><tr>' +
  head.map(v => '<th scope="col">' + esc(v) + '</th>').join("") + '</tr></thead><tbody>' +
  rows.map(([label, ...cells]) => '<tr><th scope="row">' + esc(label) + '</th>' +
    cells.map(v => "<td>" + esc(v) + "</td>").join("") + "</tr>").join("") + "</tbody></table></div>";
