"""Realtime translation: streaming PCM16 chunks, server VAD, ordered turns.

Turn detection: ``turn_detection.type`` is ``none`` (client commits explicitly)
or ``server_vad`` (server detects speech end and auto-commits). Translation
runs through the LLM proxy when configured, with MarianMT as offline fallback.
"""
import asyncio
import base64
import logging
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import torch
import webrtcvad
from fastapi import WebSocket, WebSocketDisconnect
from scipy.signal import resample_poly

from . import tts_engine
from .streaming_asr import UtteranceStreamer
from .translation import SUPPORTED_LANGS, is_supported_pair, translate_text

LOCALES = {code: locale for locale, code in SUPPORTED_LANGS.items()}
LIMIT = 25 * 48000            # bytes: 25 s of 24 kHz mono PCM16
VAD_RATE = 16000
VAD_FRAME = 480               # 30 ms at 16 kHz
VAD_FORCE_S = 20              # hard cap for one server-VAD utterance
slots = asyncio.Semaphore(2)


def decode(model, lock, raw):
    with lock, torch.inference_mode():
        samples = np.frombuffer(raw, '<i2').astype(np.float32) / 32768
        stream = UtteranceStreamer(model, endpoint_silence_s=VAD_FORCE_S, max_utterance_s=VAD_FORCE_S)
        # The utterance is already segmented. Preserve encoder caches over
        # every contiguous feature chunk and flush the trailing syllable.
        stream.audio = resample_poly(samples, 2, 3)
        events = stream._finalize()
        return events[0][1] if events else ''


class ServerVAD:
    """webrtcvad over 24 kHz input, resampled incrementally to 16 kHz frames."""

    def __init__(self, silence_ms: int, prefix_ms: int):
        self.vad = webrtcvad.Vad(2)
        self.silence_ms = silence_ms
        self.prefix_bytes = min(max(prefix_ms, 0), 1500) * 48          # 24 kHz mono PCM16: 48 bytes/ms
        self.pending = np.zeros(0, dtype=np.float32)  # unconsumed 24 kHz samples
        self.speaking = False
        self.silence_run = 0
        self.voiced_ms = 0

    def reset(self):
        self.pending = np.zeros(0, dtype=np.float32)
        self.speaking = False
        self.silence_run = 0
        self.voiced_ms = 0

    def feed(self, pcm: bytes):
        """Return 'start'/'end' events for the appended chunk."""
        events = []
        samples = np.frombuffer(pcm, '<i2').astype(np.float32) / 32768
        whole = np.concatenate([self.pending, samples])
        rate16 = resample_poly(whole, 2, 3)
        frames = len(whole) // 720
        for i in range(frames):
            frame = rate16[i * VAD_FRAME:(i + 1) * VAD_FRAME]
            voiced = self.vad.is_speech((frame * 32767).astype('<i2').tobytes(), VAD_RATE)
            if voiced:
                self.voiced_ms += 30
                self.silence_run = 0
                if not self.speaking:
                    self.speaking = True
                    events.append('start')
            elif self.speaking:
                self.silence_run += 30
                # Give isolated lead-in words enough context for language ID.
                threshold = max(self.silence_ms, 1050) if self.voiced_ms < 750 else self.silence_ms
                if self.silence_run >= threshold:
                    self.voiced_ms = 0
                    self.speaking = False
                    self.silence_run = 0
                    events.append('end')
        # Keep the sub-frame remainder for the next chunk (480 @16k = 720 @24k).
        self.pending = whole[frames * VAD_FRAME * 3 // 2:]
        return events


async def respond(send, session, rid, text, source, target):
    iid = 'item_' + uuid4().hex
    refs = dict(response_id=rid, item_id=iid, output_index=0, content_index=0)
    await send('response.created', response={'id': rid})
    item = {'id': iid, 'type': 'message', 'role': 'assistant'}
    await send('response.output_item.added', response_id=rid, output_index=0, item=item)
    if not is_supported_pair(source, target):
        raise ValueError('Unsupported language pair')
    translated = await asyncio.to_thread(
        translate_text, text, source, target, session.get('instructions'))
    await send('response.output_text.delta', delta=translated, **refs)
    await send('response.output_text.done', text=translated, language=target, **refs)
    if 'audio' in session['modalities']:
        wav, rate = await tts_engine.synthesize(translated, LOCALES[target])
        if rate != 24000:
            wav = resample_poly(wav, 24000, rate)
        pcm = (np.clip(wav, -1, 1) * 32767).astype('<i2').tobytes()
        for offset in range(0, len(pcm), 4800):
            chunk = base64.b64encode(pcm[offset:offset + 4800]).decode()
            await send('response.audio.delta', delta=chunk, **refs)
        await send('response.audio.done', **refs)
    await send('response.done', response={'id': rid, 'output': [item]})


async def serve(ws: WebSocket, model, lock, parse):
    origin = ws.headers.get('origin')
    if origin and urlsplit(origin).netloc != ws.headers.get('host'):
        return await ws.close(code=1008)
    await ws.accept()
    session: dict = dict(sr=24000, input_audio_format='pcm16', output_audio_format='pcm16',
                         turn_detection={'type': 'none'}, modalities=['text', 'audio'],
                         source_language='fr', target_language='en', auto_response=True,
                         instructions=None)
    raw = bytearray()
    pending = None
    current = None  # in-flight respond() task, cancellable on barging
    vad = ServerVAD(silence_ms=600, prefix_ms=300)
    out = asyncio.Lock()

    async def send(kind, **fields):
        # The response task and the receive loop share the socket.
        async with out:
            await ws.send_json(dict(type=kind, **fields))

    async def safe(kind, **fields):
        # Background notifications must not crash after a disconnect.
        try:
            await send(kind, **fields)
        except (OSError, WebSocketDisconnect):
            pass

    def cancel_response():
        """Abort the running response, if any (OpenAI barging semantics)."""
        nonlocal current
        task, current = current, None
        if task and not task.done():
            rid = task.rid
            task.cancel()
            return rid
        return None

    def start_response(text, source, target):
        nonlocal current
        cancelled = cancel_response()
        if cancelled:
            asyncio.create_task(safe('response.cancelled', response_id=cancelled))
        rid = 'resp_' + uuid4().hex
        task = asyncio.create_task(respond(send, session, rid,
                                           text, source, target))
        task.rid = rid

        def done(finished):
            nonlocal current
            if current is finished:
                current = None
            if not finished.cancelled():
                error = finished.exception()
                if error and not isinstance(error, WebSocketDisconnect):
                    logging.exception('Realtime inference failed', exc_info=error)
                    asyncio.create_task(safe('response.error',
                                             error={'message': 'Inference failed'}))
        task.add_done_callback(done)
        current = task

    async def commit(uid, audio, lang):
        nonlocal raw, pending
        async with slots:
            result = await asyncio.to_thread(decode, model, lock, audio)
        raw.clear()
        vad.reset()
        text, detected = parse(result)
        if detected:
            lang = detected.split('-')[0]
        if not isinstance(text, str) or len(text) > 800:
            raise ValueError('Invalid text')
        content = {'type': 'input_audio', 'transcript': text}
        await send('conversation.item.created',
                   item=dict(id=uid, type='message', role='user', content=[content]))
        if text.strip():
            await send('conversation.item.input_audio_transcription.completed',
                       item_id=uid, transcript=text, language=lang)
            dst = session['target_language'] if lang == session['source_language'] else session['source_language']
            pending = (text, lang, dst)
        else:
            pending = None

    try:
        await send('session.created', session=session)
        while True:
            event = await asyncio.wait_for(ws.receive_json(), 60)
            kind = event['type']
            if kind == 'session.update':
                opts = event['session']
                session.update({k: opts[k] for k in session if k in opts})
                td = session['turn_detection'] or {}
                if (session['sr'] != 24000 or session['input_audio_format'] != 'pcm16'
                        or session['output_audio_format'] != 'pcm16'
                        or td.get('type') not in (None, 'none', 'server_vad')
                        or any(session[k] not in LOCALES for k in ('source_language', 'target_language'))
                        or not isinstance(session['modalities'], list)
                        or (session['instructions'] is not None
                            and (not isinstance(session['instructions'], str)
                                 or len(session['instructions']) > 1000))):
                    raise ValueError('Invalid session')
                vad = ServerVAD(int(td.get('silence_duration_ms') or 600),
                                int(td.get('prefix_padding_ms') or 300))
                vad.silence_ms = min(max(vad.silence_ms, 200), 2000)
                raw.clear()
                await send('session.updated', session=session)
            elif kind == 'input_audio_buffer.append':
                data = base64.b64decode(event['audio'], validate=True)
                if not data or len(data) % 2:
                    raise ValueError('Invalid PCM length')
                server_vad = (session['turn_detection'] or {}).get('type') == 'server_vad'
                if not server_vad:
                    raw.extend(data)
                    if len(raw) > LIMIT:
                        raise ValueError('Invalid PCM length')
                    continue
                # Split large appends so a turn boundary cannot eat the next turn.
                for pos in range(0, len(data), 4800):
                    block = data[pos:pos + 4800]
                    if not vad.speaking:
                        del raw[:max(0, len(raw) - vad.prefix_bytes - 1440)]
                    raw.extend(block)
                    events = vad.feed(block)
                    if 'start' in events:
                        await send('input_audio_buffer.speech_started', audio_start_ms=0)
                        # Barging: new speech cancels the response being voiced.
                        cancelled = cancel_response()
                        if cancelled:
                            await send('response.cancelled', response_id=cancelled)
                    if 'end' in events or (vad.speaking and len(raw) >= LIMIT):
                        uid = 'item_' + uuid4().hex
                        await send('input_audio_buffer.speech_stopped', item_id=uid)
                        await send('input_audio_buffer.committed', item_id=uid)
                        await commit(uid, bytes(raw), session['source_language'])
                        if session['auto_response'] and pending:
                            start_response(*pending)
                            pending = None
            elif kind == 'input_audio_buffer.clear':
                raw.clear()
                vad.reset()
                await send('input_audio_buffer.cleared')
            elif kind in ('input_audio_buffer.commit', 'conversation.item.create'):
                audio = kind == 'input_audio_buffer.commit'
                src, dst = session['source_language'], session['target_language']
                uid = 'item_' + uuid4().hex
                if audio:
                    if len(raw) < 4800 or ((session['turn_detection'] or {}).get('type') == 'server_vad' and not vad.speaking):
                        # Streaming clients may stop on an empty buffer; only
                        # the explicit commit mode treats that as an error.
                        if (session['turn_detection'] or {}).get('type') == 'server_vad':
                            raw.clear()
                            vad.reset()
                            await send('input_audio_buffer.committed', item_id=uid)
                            continue
                        raise ValueError('Missing audio')
                    await send('input_audio_buffer.committed', item_id=uid)
                    await commit(uid, bytes(raw), src)
                else:
                    text = event['item']['content'][0]['text']
                    if not isinstance(text, str) or len(text) > 800:
                        raise ValueError('Invalid text')
                    content = {'type': 'input_text', 'text': text}
                    await send('conversation.item.created',
                               item=dict(id=uid, type='message', role='user', content=[content]))
                    pending = (text, src, dst) if text.strip() else None
                if not audio or not session['auto_response'] or not pending:
                    continue
            elif kind == 'response.cancel':
                cancelled = cancel_response()
                if cancelled:
                    await send('response.cancelled', response_id=cancelled)
                continue
            elif kind != 'response.create':
                raise ValueError('Unsupported event')
            if kind in ('input_audio_buffer.commit', 'response.create'):
                if not pending:
                    raise ValueError('No user input')
                start_response(*pending)
                pending = None
    except (WebSocketDisconnect, OSError):
        return
    except asyncio.TimeoutError:
        await ws.close(code=1001)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError):
        await send('error', error={'message': 'Invalid event, audio or language pair'})
        await ws.close(code=1008)
    except Exception:
        logging.exception('Realtime inference failed')
        await send('response.error', error={'message': 'Inference failed'})
        await ws.close(code=1011)