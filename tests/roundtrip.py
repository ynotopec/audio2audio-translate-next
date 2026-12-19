"""Run against the real service with a speech recording (requires ffmpeg)."""
import base64
import json
import subprocess
import sys
import time
from websockets.sync.client import connect

url, recording = sys.argv[1:3]
pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', recording, '-t', '4',
                               '-ac', '1', '-ar', '24000', '-f', 's16le', '-'])
with connect(url, proxy=None) as ws:
    def send(kind, **fields):
        ws.send(json.dumps(dict(type=kind, **fields)))

    def receive():
        e = json.loads(ws.recv(timeout=180))
        assert e['type'] not in ('error', 'response.error'), e
        return e

    assert receive()['type'] == 'session.created'
    send('session.update', session={'source_language': 'fr', 'target_language': 'en',
                                    'modalities': ['text', 'audio'] if '--audio' in sys.argv else ['text']})
    assert receive()['type'] == 'session.updated'
    start = time.monotonic()
    for i in range(0, len(pcm), 9600):
        send('input_audio_buffer.append', audio=base64.b64encode(pcm[i:i+9600]).decode())
    send('input_audio_buffer.commit')
    audio = bytearray()
    transcript = translation = None
    while True:
        event = receive()
        kind = event['type']
        if kind.endswith('transcription.completed'):
            transcript = event['transcript']
            print(event['language'], transcript, flush=True)
            assert transcript
        if kind == 'response.output_text.done':
            translation = event['text']
            print(event['language'], translation, round(time.monotonic()-start, 2), flush=True)
        if kind == 'response.audio.delta':
            audio.extend(base64.b64decode(event['delta'], validate=True))
        if kind == 'response.done':
            break
    assert transcript and translation and transcript != translation
    if '--audio' in sys.argv:
        assert len(audio) > 4800 and any(audio)
    print(len(audio), 'PCM bytes, elapsed:', round(time.monotonic()-start, 2))
