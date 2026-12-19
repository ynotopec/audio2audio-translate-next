"""Chromium microphone test. Pass HTTPS URL and WAV (speech then silence)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(args=[
        '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
        '--use-file-for-fake-audio-capture=' + str(Path(sys.argv[2]).resolve()) + '%noloop',
    ])
    page = browser.new_page(permissions=['microphone'])
    page.on('pageerror', lambda e: print('error', e, flush=True))
    page.on('console', lambda m: print(m.type, m.text[:180], flush=True))
    page.on('websocket', lambda s: print('socket', s.url, flush=True))
    page.goto(sys.argv[1], wait_until='domcontentloaded')
    page.locator('#toggleTTS').check(force=True)
    page.locator('#recordButton').click()
    try:
        page.wait_for_selector('#transcriptionResult .source', timeout=45000)
        print(page.locator('#transcriptionResult').inner_text(), flush=True)
        page.locator('#status').filter(has_text='Lecture').wait_for(timeout=120000)
        print(page.locator('#status').inner_text())
    finally:
        print(page.locator('#error').inner_text(), page.locator('#status').inner_text())
        browser.close()