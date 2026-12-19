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
    if '--local-ui' in sys.argv:
        root = Path(__file__).resolve().parents[1] / 'static'
        page.route(sys.argv[1].rstrip('/') + '/', lambda route: route.fulfill(
            path=root / 'html/index.html', content_type='text/html'))
        page.route('**/static/js/code.js', lambda route: route.fulfill(
            path=root / 'js/code.js', content_type='application/javascript'))
    page.add_init_script("""
        const getMic = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async options => {
            const stream = await getMic(options);
            window.micTrack = stream.getAudioTracks()[0];
            return stream;
        };
        const send = WebSocket.prototype.send;
        window.appends = [];
        WebSocket.prototype.send = function(data) {
            if (JSON.parse(data).type === 'input_audio_buffer.append') appends.push(performance.now());
            return send.call(this, data);
        };
        const play = HTMLMediaElement.prototype.play;
        HTMLMediaElement.prototype.play = function() {
            window.playStart = performance.now();
            window.trackAtPlay = micTrack.enabled;
            this.addEventListener('ended', () => window.playEnd = performance.now(), {once:true});
            return play.call(this);
        };
    """)
    page.goto(sys.argv[1], wait_until='domcontentloaded')
    if '--duplex' in sys.argv:
        page.evaluate("localStorage.setItem('pauseDuringSpeech', 'false')")
        page.reload()
    page.locator('#toggleTTS').check(force=True)
    page.locator('#recordButton').click()
    try:
        page.wait_for_selector('#transcriptionResult .text', timeout=45000)
        print(page.locator('#transcriptionResult').inner_text(), flush=True)
        page.locator('#status').filter(has_text='Lecture').wait_for(timeout=300000)
        print(page.locator('#status').inner_text())
        if '--duplex' in sys.argv:
            assert page.evaluate('micTrack.enabled')
            assert 'micro actif' in page.locator('#status').inner_text()
        else:
            assert page.locator('#pauseDuringSpeech').is_checked()
            page.locator('#status').filter(has_text='À l’écoute').wait_for(timeout=60000)
            page.wait_for_timeout(500)
            result = page.evaluate("""() => ({
                muted: window.trackAtPlay === false,
                duration: window.playEnd - window.playStart,
                during: appends.filter(t => t >= window.playStart && t <= window.playEnd).length,
                resumeMs: appends.find(t => t > window.playEnd) - window.playEnd,
                enabled: micTrack.enabled, aec: micTrack.getSettings().echoCancellation
            })""")
            print(result)
            assert result['muted'] and result['duration'] > 0 and result['during'] == 0
            assert result['enabled'] and 340 <= result['resumeMs'] < 2000
    finally:
        print(page.locator('#error').inner_text(), page.locator('#status').inner_text())
        browser.close()
