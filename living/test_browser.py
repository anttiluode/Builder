"""Optional smoke test. Install playwright and run playwright install chromium."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright


def smoke():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv('CHROME'))
        page = browser.new_page(viewport={'width': 1360, 'height': 940})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(Path(__file__).with_name('index.html').resolve().as_uri())
        page.wait_for_function('actions > 0')
        for mode in range(5):
            page.locator('nav button').nth(mode).click()
            if mode == 4:
                page.click('#switch')
            page.click('#once')
            assert page.evaluate('paused && actions >= 1')
            page.click('#world', position={'x': 120, 'y': 230})
            page.click('#leave')
            step, age = page.evaluate('[actions,age]')
            page.click('#pause')
            page.wait_for_function(f'age > {age + 6}')
            assert page.evaluate('away && actions') == step
            if mode == 4:
                assert '0 firings' not in page.evaluate('report()')
            page.click('#leave')
            with page.expect_download() as download:
                page.click('#png')
            assert download.value.path().read_bytes().startswith(bytes.fromhex('89504e47'))
            page.click('#blank')
            page.click('#reset')
        page.click('#switch')
        page.evaluate('paused=true;status()')
        assert page.evaluate('trial(["Pass","Pass","Pass","Off"],0)') == 30
        assert page.evaluate('trial(["Divide","Pass","Pass","XOR"],1)') == 40
        assert page.evaluate('trial(["Divide","Pass","Divide","Off"],2)') == 40
        assert page.evaluate('beat(["Pass","Off","AND","NOT"],[])') == [True,False,False,True]
        page.click('#once')
        assert "40 / 40" in page.inner_text('#counts')
        page.select_option('#speed','3')
        page.click('#leave')
        page.wait_for_function('paused && !away')
        assert "200 / 200 ticks" in page.inner_text('#counts')
        page.evaluate('init(0); paused=true')
        assert page.evaluate("""() => {
            for(let i=-500;i<=500;i++){
                if(sector(i*TAU/8)!==((i%8)+8)%8)return false;
                ring.turn(2);
                if(Math.abs(head.a)>Math.PI||look().includes('undefined'))return false;
            }
            return true;
        }""")
        page.evaluate("""async () => {
            for(let i=0;i<80;i++){
                await choose(true);
                if(look().includes('undefined'))throw Error('missing direction');
                if(visits.slice(-4).some(o=>dist(o,head)<20))throw Error('short loop');
            }
        }""")
        browser.close()
        assert not errors, errors


if __name__ == '__main__':
    smoke()
    print('Browser smoke test passed.')
