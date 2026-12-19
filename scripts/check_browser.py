"""Vérification facultative dans Chromium avec Playwright."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

root = Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for width in [1280,390]:
        page = browser.new_page(viewport={"width":width,"height":900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        if "--gradio" in sys.argv:
            page.goto("http://127.0.0.1:7860/")
            page.get_by_placeholder("I finally passed my exam!").fill("I miss my friend so much.")
            page.get_by_role("button",name="Analyser").first.click()
            page.wait_for_function("document.querySelector('.panel h2')?.innerText !== 'En attente du texte' && document.querySelector('.panel h2')")
            assert page.locator(".row-score").count()==7
            name = "gradio"
        else:
            page.goto((root / "Demo_hors_ligne.html").as_uri())
            page.locator("#run").click()
            assert page.locator("#warning").inner_text()
            page.get_by_text("I miss my friend so much.").click()
            assert page.locator("#result").inner_text()=="Tristesse"
            assert page.locator(".row").count()==7
            name = "portable"
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        page.screenshot(path=str(root / "data" / f"{name}-{width}.png"), full_page=True)
        page.get_by_role("button",name="Effacer").first.click()
        page.get_by_text("En attente du texte", exact=True).wait_for()
        assert page.locator("textarea").last.input_value() == ""
        print(name, width, "OK")
    browser.close()
