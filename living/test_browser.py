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
        browser.close()
        assert not errors, errors


if __name__ == '__main__':
    smoke()
    print('Browser smoke test passed.')
