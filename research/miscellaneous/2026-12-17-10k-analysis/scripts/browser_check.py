"""Exercise the finished page in Chromium from a local static HTTP server."""
from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


class QuietServer(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


class PreviewServer(ThreadingHTTPServer):
    request_queue_size = 32


VIEWPORTS = ((1920,1080), (1600,900), (1440,900), (1366,768), (1024,768), (768,1024), (390,844))


def verify_layout(page, width):
    """Check all headings and document groups against the rendered layout."""
    chapter_results = page.evaluate("""async () => {
      const results = [];
      for (const heading of document.querySelectorAll('.chapter[id], .chapter h4[id]')) {
        heading.scrollIntoView({block:'start', behavior:'instant'});
        await new Promise(requestAnimationFrame);
        const bounds=heading.getBoundingClientRect();
        results.push({id:heading.id, left:bounds.left, right:bounds.right,
                      top:bounds.top, bottom:bounds.bottom,
                      overflow: document.documentElement.scrollWidth - innerWidth});
      }
      return results;
    }""")
    assert len(chapter_results) == 60
    for r in chapter_results:
        assert r["left"] >= 0 and r["right"] <= width + 1 and r["overflow"] <= 1, r
        assert r["bottom"] > 0 and r["top"] < page.viewport_size["height"], r
    layout = page.evaluate("""() => {
      const get = name => document.querySelector(name);
      const bbox = e => {const {x,y,width,height} = e.getBoundingClientRect();return {x,y,width,height};};
      return {
        canvas: ['html','body','main','.sidebar'].map(s=>getComputedStyle(get(s)).backgroundColor),
        heroBorder:getComputedStyle(get('.hero-title')).borderTopWidth,
        meta:bbox(get('.meta')),
        widthShare:bbox(get('.chapter > p')).width/bbox(get('.chapter')).width,
        galleries:[...document.querySelectorAll('.shot-grid')].map(g=>({
          name:g.dataset.gallery,
          area:bbox(g),
          figures:[...g.querySelectorAll('.shot')].map(f=>bbox(f)),
          resized:[...g.querySelectorAll('img')].every(i=>Math.abs(bbox(i).height/bbox(i).width-
            Number(i.getAttribute('height'))/Number(i.getAttribute('width'))) < .004)
        }))
      };
    }""")
    assert layout["canvas"] == ["rgb(255, 255, 255)"] * 4, layout["canvas"]
    assert layout["heroBorder"] == "0px"
    assert 248 <= layout["meta"]["width"] <= 263 and 125 <= layout["meta"]["height"] <= 135, layout["meta"]
    assert layout["widthShare"] >= (.88 if width >= 1800 else .95), layout["widthShare"]
    for gallery in layout["galleries"]:
        figures = gallery["figures"]
        area = gallery["area"]
        name = gallery["name"]
        assert gallery["resized"], name
        if width > 760 and name in {"covers","contents","balances","income","cash"}:
            a,b,c,d,e = figures
            assert abs(a["y"]-b["y"]) < 1 and abs(c["y"]-d["y"]) < 1 and e["y"] > d["y"], name
            assert abs(e["width"]-a["width"]) < 1 and abs(e["x"] + e["width"]/2 - area["x"] - area["width"]/2) < 1, name
        if name in {"apple","exxon","jpm","equity"} or width <= 760:
            assert all(b["y"] >= a["y"]+a["height"] for a,b in zip(figures,figures[1:])), name
            for f in figures:
                assert abs(f["x"] + f["width"]/2 - area["x"] - area["width"]/2) < 1, name


def verify_graphics(page, width):
    cycle = page.locator('[data-widget="business"]')
    play = cycle.get_by_role("button", name="Play")
    assert play.bounding_box()["y"] < cycle.locator("select").bounding_box()["y"]
    assert play.evaluate("(e) => getComputedStyle(e).backgroundColor") == "rgb(252, 233, 232)"
    play.click()
    cycle.get_by_role("button",name="Pause").wait_for()
    page.wait_for_function("document.querySelector('[data-widget=business] input').value === '1'")
    cycle.get_by_role("button",name="Pause").click()
    cycle.get_by_role("button",name="Reset").click()
    assert cycle.locator("input").input_value() == "0"

    ship = page.locator('[data-widget="ship"]')
    assert ship.get_by_role("combobox").count() == 0
    for title, region, term in [
        ("Dining","dining","beverage"), ("Propulsion","propulsion","fuel"),
        ("Hull and infrastructure","hull","Drydock"), ("Cabins","cabins","occupancy"),
    ]:
        control = ship.get_by_role("button", name=title, exact=True)
        control.focus()
        page.keyboard.press("Enter" if width == 1440 else "Space")
        assert control.get_attribute("aria-pressed") == "true"
        assert ship.locator("[data-selected]").get_attribute("data-ship-region") == region
        assert term.lower() in ship.locator("#ship-description").inner_text().lower()
    graphic_bounds = ship.locator(".ship-map").bounding_box()
    workspace_bounds = ship.locator(".workspace").bounding_box()
    assert abs(graphic_bounds["x"] + graphic_bounds["width"]/2 - workspace_bounds["x"] - workspace_bounds["width"]/2) < 1
    assert graphic_bounds["width"]/workspace_bounds["width"] >= .85
    for widget in ("mix","debt"):
        figure = page.locator(f'[data-widget="{widget}"]')
        for valid in figure.locator("option").evaluate_all("(options) => options.map(o=>o.value)"):
            figure.locator("select").select_option(valid)
            assert figure.locator(".fill").first.evaluate("(e)=>getComputedStyle(e).backgroundColor") in (
                "rgb(168, 201, 222)", "rgb(138, 180, 208)")
    aapl = page.locator('[data-widget="appleMix"] .fill').first
    assert aapl.evaluate("(e)=>getComputedStyle(e).backgroundColor") == "rgb(78, 133, 116)"


def verify_page(browser, url, size, preview):
    width, height = size
    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.on("response", lambda response: errors.append(f"{response.status} {response.url}") if response.status >= 400 else None)
    page.goto(url, wait_until="load")
    page.locator(".katex").first.wait_for(state="attached")
    assert page.locator(".chapter").count() == 36
    assert page.locator(".shot").count() == 47
    assert page.locator("[data-widget]").count() == 32
    assert page.locator(".katex-error").count() == 0
    assert page.locator(".meta div").all_text_contents() == [
        "🗓️ Created:December 17, 2026", "🧰 Harness:Codex on Windows",
        "📑 Model:GPT Sol-6.2", "🧠 Reasoning:High"]
    dimensions = page.evaluate("""() => {
      const h = document.querySelector('h1');
      return {whole: document.documentElement.scrollWidth, client: document.documentElement.clientWidth,
              lines: Math.round(h.getBoundingClientRect().height / parseFloat(getComputedStyle(h).lineHeight)),
              overlap: h.getBoundingClientRect().right >
              document.querySelector('.meta').getBoundingClientRect().left};
    }""")
    if preview:
        preview.mkdir(exist_ok=True, parents=True)
        page.screenshot(path=str(preview / f"opening-{width}.png"))
    assert dimensions["whole"] <= width + 1, (size, dimensions)
    if width > 990:
        assert dimensions["lines"] == 1 and not dimensions["overlap"], dimensions
    else:
        assert not page.locator("#contents").evaluate("(e) => e.open")
    verify_layout(page,width)
    if width in (1440, 390):
        menu = page.locator("#contents")
        if width == 390:
            menu.locator(":scope > summary").click()
        page.locator('.toc a[href="#statement-links"]').click()
        ledger = page.locator('[data-widget="ledger"]')
        ledger.locator("select").select_option("borrow")
        ledger.locator("[data-post]").click()
        assert "Assets $500 = Liabilities $200 + Equity $300" in ledger.inner_text()
        ledger.locator("[data-reset]").click()
        assert "Assets $400 = Liabilities $100 + Equity $300" in ledger.inner_text()
        history = page.locator('[data-widget="history"]')
        history.locator('select[name=t]').select_option("RCL")
        history.locator('select[name=metric]').select_option("occupancy")
        assert "109.7" in history.locator("[data-point]").inner_text()
        history.locator("input").fill("0")
        assert "49.3" in history.locator("[data-point]").inner_text()
        dcf = page.locator('[data-widget="dcf"]')
        dcf.locator('[name=rate]').fill("3")
        dcf.locator('[name=tail]').fill("8")
        assert "Set WACC above perpetual growth" in dcf.inner_text()
        dcf.locator('[name=tail]').fill("2")
        assert "Enterprise value" in dcf.inner_text()
        shot = page.locator(".shot button").first
        shot.click()
        assert page.locator("dialog").evaluate("(e) => e.open")
        page.keyboard.press("Escape")
        assert not page.locator("dialog").evaluate("(e) => e.open")
        verify_graphics(page,width)
        if width == 1440:
            page.evaluate("""() => {
              for(const control of document.querySelectorAll('[data-widget] select')) {
                const previous = control.selectedIndex;
                for(let i=0;i<control.length;i++) {
                  control.selectedIndex=i;
                  control.dispatchEvent(new Event('input',{bubbles:true}));
                }
                control.selectedIndex=previous;
                control.dispatchEvent(new Event('input',{bubbles:true}));
              }
            }""")
            assert page.locator('[data-widget] .workspace').evaluate_all("(xs) => xs.every(x => x.textContent.trim())")
            assert page.evaluate("""async () => {
              const dialog=document.querySelector('#source-lightbox');
              for(const button of document.querySelectorAll('.shot button')) {
                button.click();
                if(!dialog.open) return false;
                const image=dialog.querySelector('img');
                await image.decode();
                if(!image.naturalWidth || !dialog.querySelector('strong').textContent) return false;
                dialog.close();
                await new Promise(requestAnimationFrame);
                if(document.activeElement!==button) return false;
              }
              return true;
            }""")
        page.locator("#glossary").scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, 240)")
        page.wait_for_function("document.querySelector('.toc a[aria-current=location]') !== null")
        if preview:
            for anchor in ("filing-map","dupont","valuation","text-econometrics","archive"):
                page.locator("#"+anchor).evaluate("(el) => el.scrollIntoView({block: 'start'})")
                page.wait_for_function("""(anchor) => [...document.querySelectorAll('.toc a[aria-current=location], .toc a[data-current-chapter]')]
                .some(a => a.hash === '#' + anchor)""", arg=anchor, timeout=5000)
                if width == 1440:
                    assert page.evaluate("""() => {
                      const nav = document.querySelector('.toc');
                      const link = nav.querySelector('a[aria-current=location]').getBoundingClientRect();
                      const menu = nav.getBoundingClientRect();
                      return nav.scrollHeight > nav.clientHeight && link.top >= menu.top && link.bottom <= menu.bottom;
                    }"""), anchor
                page.screenshot(path=str(preview / f"{anchor}-{width}.png"))
            for label, selector in {
                "disclosure": "#why-disclose .economic-figure", "xbrl": ".xbrl-example",
                "energy": "#exxon-mobil .economic-figure", "retail": "#walmart .economic-figure",
                "bank": "#jpmorgan-chase .economic-figure", "ship": "[data-widget=ship]",
                "cycle":"[data-widget=business]", "covers":'[data-gallery=covers]',
                "statement":'[data-gallery=balances]', "loans":'[data-gallery=jpm] .shot:last-child',
            }.items():
                page.locator(selector).evaluate("(el) => el.scrollIntoView({block:'start'})")
                page.screenshot(path=str(preview / f"{label}-{width}.png"))
        decoded = page.locator('img[loading="lazy"]').evaluate_all("""async (images) => {
          for (const image of images) {
            const eager = new Image();
            eager.src = image.src;
            try { await eager.decode(); }
            catch { return image.getAttribute('src'); }
            if (eager.naturalWidth !== Number(image.getAttribute('width'))) return image.getAttribute('src');
          }
          return null;
        }""")
        assert decoded is None, decoded
    assert not errors, (size, errors)
    page.close()
    print(f"Chromium {width}×{height}: passed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    handler = partial(QuietServer, directory=ROOT.parent)
    with PreviewServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome")
                url = f"http://127.0.0.1:{server.server_port}/{ROOT.name}.html"
                for viewport in VIEWPORTS:
                    verify_page(browser,url,viewport,args.preview)
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
