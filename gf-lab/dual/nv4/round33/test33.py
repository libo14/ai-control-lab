from playwright.sync_api import sync_playwright
from pathlib import Path as P
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',headless=True)
 t=b.new_page()
 errors=[]
 t.on('pageerror',lambda e:errors.append(str(e)))
 t.goto(P('report33.html').resolve().as_uri())
 assert not errors,errors
 assert 'AB' in t.inner_text('#view')
 t.click('#alt');assert 'CD' in t.inner_text('#view')
 t.click('#next');assert t.input_value('#idx')=='193'
 t.fill('#idx','767');assert 'path' in t.inner_text('#view')
 t.click('a');assert t.locator('meter').count()==48
 print('HTML PASS',errors)
 b.close()
