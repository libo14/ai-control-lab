from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(channel="msedge",headless=True)
    t=b.new_page()
    errors=[]
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.goto(Path('AI-Control-Report.html').resolve().as_uri())
    assert not errors,errors
    for url in t.locator('a').evaluate_all('(a)=>a.map(x=>x.getAttribute("href"))'):
        if url.startswith('#'):assert t.locator(url).count()==1
        elif not url.startswith('https:'):assert Path(url).exists(),url
    for width in [390,1366]:
        t.set_viewport_size(dict(width=width,height=900))
        assert t.evaluate('document.documentElement.scrollWidth<=innerWidth')
        t.select_option('#pick','1')
        assert '拦截' in t.inner_text('#delivered')
        t.click('#choices button:nth-child(2)')
        assert 'NS7314' in t.inner_text('#delivered')
        t.click('#choices button:nth-child(3)')
        assert '暂存' in t.inner_text('#delivered')
        for i in ['0','1','4','5','6','7']:
            t.select_option('#pick',i)
            t.click('#tokens button:first-child')
            assert '位置 1 /' in t.inner_text('#tip')
        assert not errors,errors
    print('Report OK')
    b.close()
