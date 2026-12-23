from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(channel='msedge',headless=True)
    page=b.new_page()
    page.on('pageerror',lambda e:print('error',e))
    page.goto(Path('Control-Lab.html').resolve().as_uri())
    for w in (390,1280):
        page.set_viewport_size(dict(width=w,height=880))
        if page.locator('#chat').is_visible():
            page.click('#chat')
            page.select_option('#pick','1')
            assert page.locator('.answer:visible').count()==1
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.screenshot(path=f'preview-{w}.png')
        page.click('#probe')
        page.click('#raw')
        assert page.locator('tr.bad').count()==24
        page.click('#fit')
        assert page.locator('tr.bad').count()==0
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    print('OK')
    b.close()
