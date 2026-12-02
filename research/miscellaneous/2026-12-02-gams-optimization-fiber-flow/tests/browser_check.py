"""Exercise the published static page and capture internal QA screenshots."""

import argparse
import json
from math import isclose
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

TITLE = "Forest Fibre Flow Optimization"
SUBTITLE = ("A spatial and mathematical investigation of industrial fibre allocation, transportation networks, "
            "and downstream manufacturing interdependencies in British Columbia and Ontario using "
            "GAMS (General Algebraic Modelling System).")
DEFAULT_URL = "http://127.0.0.1:8765/2026-12-02-gams-optimization-fiber-flow.html"
STUDIES = json.loads((Path(__file__).resolve().parents[1] / "results/study.json").read_text(encoding="utf-8"))["studies"]


def verify_sankeys(page, province, width, screenshots):
    chart = page.locator(f"#{province.lower()}-flow-analysis")
    selector = chart.get_by_label("Grade", exact=True)
    assert selector.evaluate("(el) => getComputedStyle(el).backgroundColor") == "rgb(251, 233, 231)"
    assert selector.locator("option").all_text_contents() == [
        "All grades", "Softwood chips", "Sawdust & shavings", "Bark & hog fuel",
    ]
    arcs = STUDIES[province]["domestic"]
    names = {facility["facility_id"]: facility["facility_name"] for facility in STUDIES[province]["facilities"]}
    for grade in ("all", "chips", "fines", "bark"):
        selector.select_option(grade)
        candidates = [arc for arc in arcs if grade == "all" or grade == arc["fibre"]]
        plots = chart.locator(".sankey-plot svg")
        assert plots.count() == 2
        assert plots.first.get_attribute("viewBox") == plots.last.get_attribute("viewBox")
        cards = chart.locator(".sankey-card")
        assert isclose(cards.first.bounding_box()["height"], cards.last.bounding_box()["height"], abs_tol=1)
        scale = None
        for plot, quantity in zip(plots.all(), ("reference_odmt", "optimized_odmt")):
            active = [arc for arc in candidates if arc[quantity] > .01]
            rendered = plot.evaluate(r"""(svg) => ({
                ribbons: Array.from(svg.querySelectorAll('.sankey-ribbon'), path => ({
                    id: path.dataset.arc, grade: path.dataset.grade, fill: path.getAttribute('fill'),
                    path: path.getAttribute('d').split(' '), title: path.querySelector('title').textContent,
                    label: path.getAttribute('aria-label'),
                })),
                labels: Array.from(svg.querySelectorAll('.sankey-label'), label => {
                    const {x, y, width, height} = label.getBBox();
                    return {x, y, width, height, name: label.getAttribute('aria-label'),
                            side: label.getAttribute('text-anchor'), text: label.textContent.trim().replace(/\s+/g, ' ')};
                }),
                width: svg.viewBox.baseVal.width, height: svg.viewBox.baseVal.height,
            })""")
            assert {row["id"] for row in rendered["ribbons"]} == {arc["arc_id"] for arc in active}
            expected = {arc["arc_id"]: arc for arc in active}
            for row in rendered["ribbons"]:
                arc = expected[row["id"]]
                origin, destination = names[arc["origin"]], names[arc["destination"]]
                assert row["label"] == row["title"] and row["title"].startswith(f"{origin} → {destination} · ")
                assert row["title"].endswith(f" · {arc[quantity]:,.0f} ODMT")
                thickness = float(row["path"][19]) - float(row["path"][2])
                assert thickness > 0
                ratio = thickness / arc[quantity]
                if scale is None:
                    scale = ratio
                assert isclose(ratio, scale, rel_tol=1e-6), (province, grade, row)
                color = {"chips": "#32816d", "fines": "#96622e", "bark": "#745884"}[row["grade"]]
                assert row["fill"] == ("#a8cf9a" if row["grade"] == "chips" and quantity == "optimized_odmt" else color)
            for side, endpoint in (("end", "origin"), ("start", "destination")):
                labels = sorted((row for row in rendered["labels"] if row["side"] == side), key=lambda row: row["y"])
                used = {arc[endpoint] for arc in active}
                expected_order = dict.fromkeys(arc[endpoint] for arc in candidates if arc[endpoint] in used)
                assert [row["name"] for row in labels] == [names[site] for site in expected_order]
                assert rendered["height"] >= (192 + 7 * len(used)) * rendered["width"] / 450 * 1.2
                bottom = 0
                for row in labels:
                    assert row["text"] == row["name"]
                    assert row["x"] >= 0 and row["x"] + row["width"] <= rendered["width"], (province, width, grade, row)
                    assert row["y"] >= bottom, (province, width, grade, row)
                    bottom = row["y"] + row["height"]
                assert bottom <= rendered["height"]
        if width in (1440, 390) or grade == "all":
            chart.locator(".sankeys").screenshot(path=str(screenshots / f"sankey-{province}-{width}-{grade}.png"),
                                                 style=".sidebar { visibility: hidden; }")
    selector.focus()
    selector.press("Home")
    assert selector.input_value() == "all"
    assert selector.evaluate("(el) => el.matches(':focus-visible')")


def verify(page, base, width, height, screenshots):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type in ("warning", "error") else None)
    page.on("response", lambda response: errors.append(f"{response.status} {response.url}") if response.status >= 400 else None)
    page.goto(base, wait_until="networkidle")
    page.wait_for_selector(".hero-result")
    assert page.title() == TITLE
    assert page.locator("h1").inner_text() == TITLE
    assert page.locator(".subtitle").inner_text() == SUBTITLE
    assert page.locator(".subtitle em").inner_text() == "GAMS (General Algebraic Modelling System)"
    assert page.locator(".katex").count() >= 80
    assert page.locator(".research-info dt").count() == 4
    assert page.locator(".research-info dt span").all_text_contents() == ["📅", "💻", "🧩", "🧠"]
    if width >= 1280:
        assert page.locator("h1").evaluate("""(title) => {
            const range = document.createRange();
            range.selectNodeContents(title);
            return range.getClientRects().length === 1;
        }""")
        banner = page.locator(".research-info").bounding_box()
        assert 233 <= banner["width"] <= 253 and 105 <= banner["height"] <= 121
        for selector in ("h1", ".subtitle"):
            bounds = page.locator(selector).bounding_box()
            assert bounds["x"] + bounds["width"] < banner["x"]
    assert page.evaluate("document.documentElement.scrollWidth") == width
    overflowing = page.locator(".formula, .notation").evaluate_all("(xs) => xs.filter(x => x.scrollWidth > x.clientWidth+2).map(x=>x.textContent)")
    assert not overflowing, overflowing
    page.screenshot(path=str(screenshots / f"hero-{width}x{height}.png"))
    assert page.locator(".material-grid strong").all_text_contents() == ["Lumber", "Wood chips", "Sawdust", "Shavings", "Bark"]
    assert page.locator(".material-grid use").evaluate_all("(figures) => figures.every(f => f.getBBox().width > 0)")
    assert page.locator(".opening #opening-caption, .opening #cascade-note").count() == 0
    assert page.locator(".opening #cascade-controls + p").count() == 1
    for grade, expected, snippet in (
        ("chips", ["pulp", "paper"], "virgin fibre"),
        ("fines", ["panel", "pellet", "energy"], "bulk density"),
        ("bark", ["energy"], "compatible boilers"),
    ):
        page.locator(f'#cascade-controls [data-fibre="{grade}"]').click()
        assert page.locator(f'#cascade-controls [data-fibre="{grade}"]').get_attribute("aria-pressed") == "true"
        highlights = page.locator(".cascade-active[data-cascade-branch]").evaluate_all("(nodes) => nodes.map(x => x.dataset.cascadeBranch)")
        assert highlights == ["sawmill", "truck", *expected]
        assert page.locator('[data-cascade-spine="*"]').evaluate("(node) => node.classList.contains('cascade-active')")
        assert snippet in page.locator("#cascade-note").inner_text()
    assert page.locator(".cascade-active .cascade-moving").first.evaluate("(p) => getComputedStyle(p).animationName") == "fibre-flow"
    page.emulate_media(reduced_motion="reduce")
    assert page.locator(".cascade-active .cascade-moving").first.evaluate("(p) => getComputedStyle(p).animationName") == "none"
    page.emulate_media(reduced_motion="no-preference")
    page.locator('#cascade-controls [data-fibre="chips"]').click()
    if width in (1440, 390):
        page.locator(".cascade-figure").screenshot(path=str(screenshots / f"cascade-{width}.png"), animations="disabled")
    assert page.locator("#introduction h3, #cascade h3").count() == 0
    assert page.locator("#introduction .introduction-list li").count() == 5
    assert page.locator("#data h3").count() == 7
    assert page.locator("#toc a[href='#demand-estimation']").count() == 0
    assert page.locator("#demand-estimation").count() == 1
    assert "ODMT (oven-dry metric tonnes)" in page.locator("#introduction").inner_text()
    odmt_panel = page.locator("#facility-identity + p + #odmt")
    assert odmt_panel.locator("h4").inner_text() == "Oven-dry metric tonnes (ODMT): A common measurement basis"
    assert odmt_panel.evaluate("(el) => getComputedStyle(el).backgroundColor") == "rgb(252, 240, 229)"
    assert odmt_panel.locator("a").get_attribute("href") == "#freight-cost"
    assert page.locator("#odmt + #supply-estimation").count() == 1
    assert page.locator("#toc a[href='#odmt']").count() == 0
    assert page.locator("a[href^='#']").evaluate_all("(links) => links.every(a => document.getElementById(a.hash.slice(1)))")
    if width in (1440, 390):
        odmt_panel.screenshot(path=str(screenshots / f"odmt-{width}.png"))
    recovery = page.locator('input[name="recovery"]')
    recovery.focus()
    recovery.press("ArrowRight")
    assert "51%" in page.locator("#balance output").first.inner_text()
    assert page.locator("#matrix-demo option").all_text_contents() == [
        "Sawmill A → Pulp mill A", "Sawmill A → Pulp mill B", "Sawmill B → Pulp mill A", "Sawmill B → Pulp mill B",
    ]
    for i in range(4):
        page.locator("#matrix-demo select").select_option(str(i))
        assert page.locator("#matrix-demo .matrix-selected").count() == 1
        assert page.locator("#matrix-demo tbody td").all_text_contents() == [
            str(int(i // 2 == 0)), str(int(i // 2 == 1)), str(int(i % 2 == 0)), str(int(i % 2 == 1)),
        ]
    if width >= 1280:
        assert page.locator("#matrix-demo .matrix-column table").bounding_box()["width"] <= 260
    if width in (1440, 390):
        page.locator("#matrix-demo").screenshot(path=str(screenshots / f"matrix-{width}.png"))
        page.locator("#duality + p + .formula").screenshot(path=str(screenshots / f"dual-{width}.png"))

    for province in ("BC", "ON"):
        chapter, number, title, count = {
            "BC": ("british-columbia", 5, "Fibre availability, industrial demand and spatial allocation", 9),
            "ON": ("ontario", 6, "Fibre generation, transportation accessibility and reference allocation", 10),
        }[province]
        headings = page.locator(f"#{chapter} > h3").all_text_contents()
        assert [heading.split()[0] for heading in headings] == [f"{number}.{i}" for i in range(1, count + 1)]
        assert headings[3] == f"{number}.4 {title}"
        for anchor in ("bc-demand", "bc-routes", "bc-reference") if province == "BC" else ("on-corridors", "on-reference"):
            assert page.locator(f"#{chapter} .provincial-narrative p#{anchor}").count() == 1
            assert page.locator(f"#toc a[href='#{anchor}']").count() == 0
        verify_sankeys(page, province, width, screenshots)
        atlas = page.locator(f'[data-atlas="{province}"]')
        view = atlas.locator('[data-field="view"]')
        scope = atlas.locator('[data-field="scope"]')
        assert atlas.locator(".map-svg").count() == 2
        maps = atlas.locator(".map-svg")
        assert maps.first.locator(".focal-boundary").evaluate("(p) => getComputedStyle(p).fill") == "rgb(250, 240, 228)"
        assert maps.first.locator(".boundary:not(.focal-boundary)").first.evaluate("(p) => getComputedStyle(p).fill") == "rgb(233, 233, 231)"
        for grade, dash in (("chips", "none"), ("fines", "8px, 4px"), ("bark", "1px, 4.3px")):
            line = maps.first.locator(f".route-focus .route-{grade}").first
            swatch = atlas.locator(f".legend .route-swatch .route-{grade}")
            assert swatch.locator("..").bounding_box()["width"] == 42
            assert swatch.evaluate("(p) => getComputedStyle(p).strokeDasharray") == dash
            assert line.evaluate("(p) => getComputedStyle(p).strokeDasharray") == dash
            assert line.get_attribute("stroke") == swatch.get_attribute("stroke")
        atlas.locator('[data-pan="+"]').click()
        assert maps.nth(0).locator("g").first.get_attribute("transform") == maps.nth(1).locator("g").first.get_attribute("transform")
        assert "1.28" in maps.nth(0).locator("g").first.get_attribute("transform")
        atlas.locator('[data-pan="reset"]').click()
        maps.first.locator(".route-focus").first.focus()
        assert "Reference" in atlas.locator(".map-inspector").inner_text()
        route = maps.first.locator(".route-focus").first
        route.press("Enter")
        assert route.get_attribute("aria-pressed") == "true"
        assert maps.first.locator(".route-selection .flow-casing").get_attribute("d") == route.locator(".flow").get_attribute("d")
        route.press("Escape")
        assert route.get_attribute("aria-pressed") == "false"
        assert maps.first.locator(".route-selection path").count() == 0
        maps.first.locator(".map-site").first.focus()
        assert "Reported point" in atlas.locator(".map-inspector").inner_text()
        canvas = maps.first
        canvas.focus()
        canvas.press("ArrowRight")
        assert "translate(-22 0)" in canvas.locator("g").first.get_attribute("transform")
        assert canvas.locator("g").first.get_attribute("transform") == maps.last.locator("g").first.get_attribute("transform")
        atlas.locator('[data-pan="reset"]').click()
        if province == "BC" or width in (1440, 390):
            page.locator(f"#{province.lower()}-geography").evaluate("(el) => el.scrollIntoView({block:'start',behavior:'instant'})")
            page.wait_for_timeout(160)
            page.screenshot(path=str(screenshots / f"atlas-{province}-{width}x{height}.png"))
        view.select_option("transition")
        slider = atlas.locator('input[type="range"]')
        previous = atlas.locator("[data-total]").inner_text()
        slider.focus()
        slider.press("End")
        assert atlas.locator("[data-total]").inner_text() != previous
        scope.select_option("external")
        assert atlas.locator(".map-site").count() >= 2
        scope.select_option("domestic")
        for key in ("geo", "volume", "road", "reference", "optimal", "delta", "savings", "closure"):
            view.select_option(key)
            assert atlas.locator(".map-svg").count() == 1
            if key not in ("geo", "volume", "savings"):
                assert atlas.locator(".flow").count() > 0, (province, key)
        view.select_option("compare")
        before = atlas.locator(".flow").count()
        atlas.locator('[data-field="min"]').select_option("25000")
        assert atlas.locator(".flow").count() <= before
        atlas.locator('[data-field="min"]').select_option("0")
        atlas.locator('[data-field="fibre"]').select_option("chips")
        assert atlas.locator(".flow").count() > 0
        atlas.locator('[data-field="fibre"]').select_option("*")

    page.locator('#distribution select').nth(1).select_option("cost")
    assert "Cumulative freight" in page.locator("#distribution svg").get_attribute("aria-label")
    page.locator('#carbon-chart select').select_option("ON")
    assert "Ontario" in page.locator("#carbon-chart .legend").inner_text()
    contents = page.locator("#contents")
    if width < 790:
        assert not contents.get_attribute("open") == ""
        contents.locator("> summary").click()
    page.locator('#toc a[href="#ontario"]').click()
    assert page.evaluate("location.hash") == "#ontario"
    page.wait_for_function("document.querySelector('#toc a[href=\"#ontario\"]').getAttribute('aria-current') === 'true'")
    for anchor, chapter, active in (("industrial-economics", "introduction", "true"), ("residue-grades", "cascade", "true"),
                                     ("demand-estimation", "supply-estimation", "location"),
                                     ("bc-demand", "bc-supply", "location"), ("bc-routes", "bc-supply", "location"),
                                     ("bc-reference", "bc-supply", "location"), ("on-corridors", "on-margins", "location"),
                                     ("on-reference", "on-margins", "location")):
        page.evaluate("(id) => { location.hash = id; }", anchor)
        page.wait_for_function("([id, value]) => document.querySelector('#toc a[href=\"#'+id+'\"]').getAttribute('aria-current') === value",
                               arg=[chapter, active])
    panel = page.locator("#gams-code details").first
    panel.locator("summary").click()
    panel.locator("pre .code-key").first.wait_for()
    source = panel.locator("pre").inner_text()
    assert "solve example" in source
    if width == 1440:
        panel.get_by_role("button", name="Copy code").click()
        panel.get_by_role("button", name="Copied").wait_for()
        clipboard = page.evaluate("navigator.clipboard.readText()").replace("\r\n", "\n")
        assert clipboard == panel.locator("pre code").text_content()
        with page.expect_download() as capture:
            panel.get_by_role("link", name="Download source").click()
        assert capture.value.suggested_filename == "introductory_transport.gms"
        for link in page.locator("a[download]").evaluate_all("(xs) => [...new Set(xs.map(a=>a.href))]"):
            assert page.request.head(link).ok, link
    assert page.evaluate("document.documentElement.scrollWidth") == width
    if width in (1440, 390):
        for anchor, chapter in (("bc-reference", "bc-supply"), ("on-reference", "on-margins")):
            page.goto("about:blank")
            page.goto(f"{base}#{anchor}", wait_until="networkidle")
            page.wait_for_selector(".hero-result")
            page.wait_for_function("""([anchor, chapter]) => {
                const y = document.getElementById(anchor).getBoundingClientRect().top;
                const active = document.querySelector('#toc a[href="#' + chapter + '"]');
                return y >= 0 && y < innerHeight / 2 && active.getAttribute('aria-current') === 'location';
            }""", arg=[anchor, chapter], timeout=5000)
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--browser")
    parser.add_argument("--screenshots", required=True, type=Path)
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as tools:
        browser = tools.chromium.launch(executable_path=args.browser)
        for width, height in ((1920, 1080), (1536, 864), (1440, 900), (1280, 800), (390, 844)):
            context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2,
                                          accept_downloads=True)
            origin = urlparse(args.url)
            context.grant_permissions(["clipboard-read", "clipboard-write"], origin=f"{origin.scheme}://{origin.netloc}")
            verify(context.new_page(), args.url, width, height, args.screenshots)
            print(f"PASS {width} x {height}", flush=True)
            context.close()
        browser.close()
