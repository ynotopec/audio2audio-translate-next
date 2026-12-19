"""Run against the real service with a speech recording (requires ffmpeg).

Default: explicit commit (turn_detection none). With --vad: stream 100 ms
chunks with server_vad and assert speech_started/stopped were emitted.
With --cancel: cancel the first response, then run a follow-up turn to
prove the connection recovers.
"""
import base64
import json
import subprocess
import sys
import time
from websockets.sync.client import connect

url, recording = sys.argv[1:3]
vad = '--vad' in sys.argv
cancel = '--cancel' in sys.argv
pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', recording, '-t', '4',
                               '-ac', '1', '-ar', '24000', '-f', 's16le', '-'])
with connect(url, proxy=None, ping_interval=None) as ws:
    def send(kind, **fields):
        ws.send(json.dumps(dict(type=kind, **fields)))

    def receive():
        e = json.loads(ws.recv(timeout=180))
        assert e['type'] not in ('error', 'response.error'), e
        return e

    assert receive()['type'] == 'session.created'
    session = {'source_language': 'fr', 'target_language': 'en',
               'modalities': ['text', 'audio'] if '--audio' in sys.argv else ['text']}
    if vad:
        session['turn_detection'] = {'type': 'server_vad', 'silence_duration_ms': 600}
    send('session.update', session=session)
    assert receive()['type'] == 'session.updated'
    start = time.monotonic()
    step = 4800 if vad else 9600  # 100 ms streaming chunks vs bulk
    for i in range(0, len(pcm), step):
        send('input_audio_buffer.append', audio=base64.b64encode(pcm[i:i+step]).decode())
        if vad:
            time.sleep(step / 48000)
    if vad:
        for _ in range(16):
            send('input_audio_buffer.append', audio=base64.b64encode(bytes(step)).decode())
            time.sleep(0.1)
    else:
        send('input_audio_buffer.commit')
    audio = bytearray()
    transcript = translation = None
    speech_started = speech_stopped = False
    while True:
        event = receive()
        kind = event['type']
        if kind == 'input_audio_buffer.speech_started':
            speech_started = True
        if kind == 'input_audio_buffer.speech_stopped':
            speech_stopped = True
        if kind.endswith('transcription.completed'):
            transcript = event['transcript']
            print(event['language'], transcript, flush=True)
            assert transcript
            if '--expect-source' in sys.argv:
                assert event['language'] == sys.argv[sys.argv.index('--expect-source') + 1], event
        if kind == 'response.output_text.done':
            translation = event['text']
            print(event['language'], translation, round(time.monotonic()-start, 2), flush=True)
        if kind == 'response.audio.delta':
            audio.extend(base64.b64decode(event['delta'], validate=True))
        if kind == 'response.created' and cancel:
            send('response.cancel')
        if kind == 'response.cancelled':
            print('cancelled', event['response_id'], flush=True)
            assert event['response_id'] == created_id, event
            break
        if kind == 'response.done':
            assert not cancel, 'response.done raced the cancellation'
            break
        if kind == 'response.created':
            created_id = event['response']['id']
    if cancel:
        # Follow-up turn proves the socket and pipeline recover after cancel.
        send('conversation.item.create', item={'type': 'message', 'role': 'user',
              'content': [{'type': 'input_text', 'text': 'Bonjour, comment allez-vous ?'}]})
        send('response.create')
        while True:
            event = receive()
            if event['type'] == 'response.output_text.done':
                print(event['language'], event['text'], flush=True)
                assert event['text'] and 'Bonjour' not in event['text']
            if event['type'] == 'response.done':
                break
        print('recovered after cancel')
        sys.exit(0)
    assert transcript and translation and transcript != translation
    if vad:
        assert speech_started and speech_stopped, 'server VAD events missing'
    if '--audio' in sys.argv:
        assert len(audio) > 4800 and any(audio)
    print(len(audio), 'PCM bytes, elapsed:', round(time.monotonic()-start, 2))