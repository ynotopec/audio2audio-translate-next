"""Realtime translation: client VAD, 24 kHz mono PCM16, ordered turns."""
import asyncio
import base64
import logging
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import torch
from fastapi import WebSocket, WebSocketDisconnect
from scipy.signal import resample_poly

from . import tts_engine
from .streaming_asr import UtteranceStreamer
from .translation import SUPPORTED_LANGS, is_supported_pair, translate_text

LOCALES = {code: locale for locale, code in SUPPORTED_LANGS.items()}
LIMIT = 16 * 48000
slots = asyncio.Semaphore(2)


def decode(model, lock, raw):
    with lock, torch.inference_mode():
        samples = np.frombuffer(raw, '<i2').astype(np.float32) / 32768
        stream = UtteranceStreamer(model, endpoint_silence_s=20, max_utterance_s=20)
        # The client already segmented the utterance. Preserve encoder caches
        # over every contiguous feature chunk and flush the trailing syllable.
        stream.audio = resample_poly(samples, 2, 3)
        events = stream._finalize()
        return events[0][1] if events else ''


async def respond(send, session, text, source, target):
    rid, iid = 'resp_' + uuid4().hex, 'item_' + uuid4().hex
    refs = dict(response_id=rid, item_id=iid, output_index=0, content_index=0)
    await send('response.created', response={'id': rid})
    item = {'id': iid, 'type': 'message', 'role': 'assistant'}
    await send('response.output_item.added', response_id=rid, output_index=0, item=item)
    if not is_supported_pair(source, target):
        raise ValueError('Unsupported language pair')
    translated = await asyncio.to_thread(translate_text, text, source, target)
    await send('response.output_text.delta', delta=translated, **refs)
    await send('response.output_text.done', text=translated, language=target, **refs)
    if 'audio' in session['modalities']:
        wav, rate = await tts_engine.synthesize(translated, LOCALES[target])
        if rate != 24000:
            wav = resample_poly(wav, 24000, rate)
        pcm = (np.clip(wav, -1, 1) * 32767).astype('<i2').tobytes()
        for offset in range(0, len(pcm), 4800):
            chunk = base64.b64encode(pcm[offset:offset+4800]).decode()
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
                   source_language='fr', target_language='en', auto_response=True)
    raw = bytearray()
    pending = None

    async def send(kind, **fields):
        await ws.send_json(dict(type=kind, **fields))

    try:
        await send('session.created', session=session)
        while True:
            event = await asyncio.wait_for(ws.receive_json(), 60)
            kind = event['type']
            if kind == 'session.update':
                opts = event['session']
                session.update({k: opts[k] for k in session if k in opts})
                if (session['sr'] != 24000 or session['input_audio_format'] != 'pcm16'
                        or session['output_audio_format'] != 'pcm16'
                        or (session['turn_detection'] or {}).get('type') not in (None, 'none')
                        or any(session[k] not in LOCALES for k in ('source_language', 'target_language'))
                        or not isinstance(session['modalities'], list)):
                    raise ValueError('Invalid session')
                await send('session.updated', session=session)
            elif kind == 'input_audio_buffer.append':
                data = base64.b64decode(event['audio'], validate=True)
                if len(data) % 2 or len(raw) + len(data) > LIMIT:
                    raise ValueError('Invalid PCM length')
                raw.extend(data)
            elif kind == 'input_audio_buffer.clear':
                raw.clear()
                await send('input_audio_buffer.cleared')
            elif kind in ('input_audio_buffer.commit', 'conversation.item.create'):
                audio = kind == 'input_audio_buffer.commit'
                src, dst = session['source_language'], session['target_language']
                uid = 'item_' + uuid4().hex
                if audio:
                    if len(raw) < 4800:
                        raise ValueError('Missing audio')
                    await send('input_audio_buffer.committed', item_id=uid)
                    async with slots:
                        result = await asyncio.to_thread(decode, model, lock, raw)
                    raw.clear()
                    text, detected = parse(result)
                    lang = (detected or src).split('-')[0]
                    if lang != src:
                        dst, src = src, lang
                else:
                    text = event['item']['content'][0]['text']
                if not isinstance(text, str) or len(text) > 800:
                    raise ValueError('Invalid text')
                content = {'type': 'input_audio', 'transcript': text} if audio else {'type': 'input_text', 'text': text}
                await send('conversation.item.created', item=dict(id=uid, type='message', role='user', content=[content]))
                if audio:
                    await send('conversation.item.input_audio_transcription.completed', item_id=uid, transcript=text, language=src)
                pending = (text, src, dst) if text.strip() else None
                if not audio or not session['auto_response'] or not pending:
                    continue
            elif kind != 'response.create':
                raise ValueError('Unsupported event')
            if kind in ('input_audio_buffer.commit', 'response.create'):
                if not pending:
                    raise ValueError('No user input')
                async with slots:
                    await respond(send, session, *pending)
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