"""Vérification facultative dans Chromium avec Playwright."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

root = Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for width in [1280,390]:
        page = browser.new_page(viewport={"width":width,"height":900})
        page.set_default_timeout(120_000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        if "--gradio" in sys.argv:
            page.goto("http://127.0.0.1:7860/")
            page.get_by_role("button",name="I miss my friend so much.").click()
            page.wait_for_function("document.querySelector('#entry textarea').value === 'I miss my friend so much.'")
            page.get_by_role("button",name="Analyser").first.click()
            page.wait_for_function("document.querySelector('.panel h2')?.innerText !== 'En attente du texte' && document.querySelector('.panel h2')")
            assert page.locator(".row-score").count()==7
            assert page.locator(".panel h2").inner_text()=="Tristesse"
            assert page.locator(".faces svg").count()==5
            if width==1280:
                page.screenshot(path=str(root/"data/app_resultat.png"),full_page=True)
            page.get_by_role("button",name="Comparer les modèles").click()
            page.locator("#findings tbody tr").first.wait_for()
            assert page.locator("#findings tbody tr").count()==int(page.locator(".status").inner_text().split()[0])
            page.get_by_role("button",name="Influence des mots").click()
            page.locator("#findings .impact").first.wait_for()
            page.get_by_text("Fiabilité par émotion sur le jeu de test").click()
            rows = page.locator(".by-class tbody tr")
            rows.first.wait_for()
            assert rows.count() == 7
            assert page.locator(".heat tbody td").count()==49
            page.locator("#audit input[type=range]").press("Home")
            page.wait_for_function("document.querySelector('.indicators strong')?.textContent === '4 968 / 4 968'")
            assert sum(int(value) for value in rows.locator("td:nth-child(3)").all_inner_texts()) == 4968
            if "Fusion" in page.locator("#entry input").first.input_value():
                assert rows.first.locator("td").count() == 6
                page.get_by_placeholder("I finally passed my exam!").fill("Maybe that is fine.")
                page.get_by_text("En attente du texte", exact=True).wait_for()
                page.get_by_role("button",name="Analyser").first.click()
                page.locator(".panel .caution").wait_for()
                if width==1280:
                    page.get_by_text("Fiabilité par émotion sur le jeu de test").click()
                    page.wait_for_timeout(500)
                    page.screenshot(path=str(root/"data/app_incertain.png"),full_page=True)
                    page.get_by_text("Fiabilité par émotion sur le jeu de test").click()
            if int(page.locator(".status").inner_text().split()[0]) == 7:
                page.locator("#choice input").first.click()
                page.locator("#choice").get_by_text("situations").first.click(timeout=8000)
                page.wait_for_function("document.querySelector('.indicators strong')?.textContent === '754 / 754'")
                assert sum(int(v) for v in rows.locator("td:nth-child(3)").all_inner_texts()) == 754
                assert "ISEAR" in page.locator("#audit").inner_text()
                page.get_by_role("button",name="I found a worm in my salad.").click()
                page.wait_for_function("document.querySelector('#entry textarea').value === 'I found a worm in my salad.'")
                page.get_by_role("button",name="Analyser").first.click()
                page.locator(".panel .possibilities").wait_for()
                assert "crowd-enVENT" in page.locator(".panel .hint").inner_text()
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
