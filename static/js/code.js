(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  function wavBlob(parts) {
    const size = parts.reduce((n, p) => n + p.length, 0);
    if (!size) throw new Error('Empty audio');
    const header = new DataView(new ArrayBuffer(44));
    for (const [at, text] of [[0, 'RIFF'], [8, 'WAVEfmt '], [36, 'data']]) {
      [...text].forEach((c, i) => header.setUint8(at + i, c.charCodeAt(0)));
    }
    for (const [at, value] of [[4, size + 36], [16, 16], [24, 24000], [28, 48000], [40, size]]) {
      header.setUint32(at, value, true);
    }
    for (const [at, value] of [[20, 1], [22, 1], [32, 2], [34, 16]]) header.setUint16(at, value, true);
    return new Blob([header, ...parts], { type: 'audio/wav' });
  }

  // One cancellable turn per socket. Keep the original ordered queues and
  // sentence joining: only translate after the source sentence is complete.
  function realtime(source, target, signal, { pcm, text, speak = false }) {
    return new Promise((resolve, reject) => {
      signal.throwIfAborted();
      const url = new URL('/v1/realtime', location.href);
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const socket = new WebSocket(url);
      const audio = [];
      let translation = '';
      const send = (type, fields = {}) => socket.send(JSON.stringify({ type, ...fields }));
      function finish(result) {
        signal.removeEventListener('abort', abort);
        socket.onclose = socket.onerror = socket.onmessage = null;
        socket.close();
        if (result === undefined) reject(new Error('Realtime unavailable'));
        else resolve(result);
      }
      const abort = () => finish();
      signal.addEventListener('abort', abort, { once: true });
      socket.onclose = socket.onerror = abort;
      socket.onmessage = ({ data }) => {
        try {
          const e = JSON.parse(data);
          switch (e.type) {
            case 'session.created':
              send('session.update', { session: {
                source_language: source, target_language: target,
                input_audio_format: 'pcm16', output_audio_format: 'pcm16', sr: 24000,
                turn_detection: { type: 'none' }, auto_response: false,
                modalities: speak ? ['text', 'audio'] : ['text'],
              } });
              break;
            case 'session.updated':
              if (pcm) {
                for (let i = 0; i < pcm.length; i += 9600) {
                  send('input_audio_buffer.append', { audio: btoa(String.fromCharCode(...pcm.subarray(i, i + 9600))) });
                }
                send('input_audio_buffer.commit');
              } else {
                send('conversation.item.create', { item: { type: 'message', role: 'user', content: [{ type: 'input_text', text }] } });
                send('response.create');
              }
              break;
            case 'conversation.item.input_audio_transcription.completed':
              finish({ transcription: e.transcript, detected_lang: e.language });
              break;
            case 'response.output_text.done': translation = e.text; break;
            case 'response.audio.delta': audio.push(Uint8Array.from(atob(e.delta), c => c.charCodeAt(0))); break;
            case 'response.done': finish(speak ? wavBlob(audio) : translation); break;
            case 'error': case 'response.error': abort(); break;
          }
        } catch { abort(); }
      };
    });
  }

  const view = $('workspace');
  const log = $('transcriptionResult');
  const mic = $('recordButton');
  const tts = $('toggleTTS');
  const languageList = $('langSelect');
  const languages = [...languageList.options];
  const names = new Map(languages.map(option => [option.value, option.textContent]));
  const read = key => { try { return localStorage.getItem(key); } catch { return null; } };
  const save = (key, value) => { try { localStorage.setItem(key, value); } catch {} };
  const pauseDuringSpeech = $('pauseDuringSpeech');
  pauseDuringSpeech.checked = read('pauseDuringSpeech') !== 'false';
  pauseDuringSpeech.onchange = () => save('pauseDuringSpeech', pauseDuringSpeech.checked);
  const savedLanguage = (key, fallback) => names.has(read(key)) ? read(key) : fallback;
  let primary = savedLanguage('primaryLang', 'fr');
  let target = savedLanguage('targetLang', 'en');
  if (target === primary) target = primary === 'fr' ? 'en' : 'fr';
  const history = [];
  const voices = new Map();
  let nextVoice = 1;
  const State = {
    recording: false, starting: false, closing: false, duplex: true,
    stream: null, audioContext: null, processor: null, socket: null,
    muted: false, resumeTimer: null, resetPCM: null,
  };

  function warn(message) {
    $('error').querySelector('span').textContent = message;
    $('error').hidden = false;
  }

  function status() {
    const { recording, starting, closing } = State;
    mic.disabled = starting || (!recording && closing);
    mic.classList.toggle('live', recording);
    mic.querySelector('span').textContent = recording ? 'Arrêter' : 'Démarrer';
    pauseDuringSpeech.disabled = recording || starting;
    $('clear').disabled = recording || starting || closing;
    $('saveLogButton').disabled = !history.length || closing;
    for (const id of ['primary', 'target', 'swap']) $(id).disabled = recording || starting;
    $('status').classList.toggle('live', recording && !State.muted);
    $('status').textContent = starting ? 'Autorisez le micro…'
      : playing && recording && State.duplex ? 'Lecture · micro actif'
      : playing ? (recording ? 'Lecture · micro en pause' : 'Lecture en cours')
      : recording ? (State.muted ? 'Micro en pause' : 'À l’écoute · VAD serveur')
      : closing ? 'Finalisation…' : 'Micro arrêté';
  }

  function updatePair() {
    for (const [id, lang, label] of [['primary', primary, 'Langue principale'], ['target', target, 'Seconde langue']]) {
      $(id).textContent = names.get(lang).replace(' (États-Unis)', '').replace(' (Brésil)', '');
      $(id).title = names.get(lang);
      $(id).setAttribute('aria-label', label + ' : ' + names.get(lang));
    }
    save('primaryLang', primary);
    save('targetLang', target);
  }

  const normalize = value => value.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
  let editing;
  function filterLanguages() {
    const query = normalize($('search').value.trim());
    const matches = languages.filter(o => normalize(o.textContent).includes(query) || o.value === query);
    languageList.replaceChildren(...matches);
    const current = editing === 'primary' ? primary : target;
    languageList.value = matches.find(o => o.value === current)?.value || matches[0]?.value || '';
    $('noMatch').hidden = !!matches.length;
    $('apply').disabled = !matches.length;
  }
  for (const id of ['primary', 'target']) {
    $(id).onclick = () => {
      editing = id;
      $('languageTitle').textContent = id === 'primary' ? 'Langue principale' : 'Seconde langue';
      $('search').value = '';
      filterLanguages();
      $('languages').showModal();
      $('search').focus();
    };
  }
  $('search').oninput = filterLanguages;
  $('languages').querySelector('form').onsubmit = event => {
    event.preventDefault();
    const lang = languageList.value;
    if (!names.has(lang)) return;
    if (editing === 'primary') {
      if (lang === target) target = primary;
      primary = lang;
    } else {
      if (lang === primary) primary = target;
      target = lang;
    }
    updatePair();
    $('languages').close();
  };
  $('swap').onclick = () => { [primary, target] = [target, primary]; updatePair(); };
  $('settings').onclick = () => $('preferences').showModal();
  document.querySelectorAll('.close').forEach(button => {
    button.onclick = () => button.closest('dialog').close();
  });
  $('dismiss').onclick = () => { $('error').hidden = true; };
  $('expand').onclick = async () => {
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!view.classList.contains('expanded') && view.requestFullscreen) {
      try { await view.requestFullscreen(); return; } catch {}
    }
    view.classList.toggle('expanded');
    syncFullscreen();
  };
  function syncFullscreen() {
    const expanded = !!document.fullscreenElement || view.classList.contains('expanded');
    $('expand').setAttribute('aria-pressed', String(expanded));
    $('expand').textContent = expanded ? 'Réduire' : 'Plein écran';
  }
  document.addEventListener('fullscreenchange', syncFullscreen);
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !document.querySelector('dialog[open]')) {
      view.classList.remove('expanded');
      syncFullscreen();
    }
  });
  function appearance() {
    view.classList.toggle('face', $('face').checked);
    view.classList.toggle('hide-original', !$('original').checked);
    view.style.setProperty('--size', $('size').value + 'rem');
  }
  for (const id of ['face', 'original', 'size']) $(id).onchange = appearance;

  const speech = [];
  let current = null;
  let playing = false;
  function cancelSpeech() {
    speech.length = 0;
    if (current) {
      current.controller.abort();
      finishSpeech(current);
    }
  }
  function finishSpeech(task) {
    if (current !== task) return;
    current = null;
    clearTimeout(task.timeout);
    if (task.mediaNode) task.mediaNode.disconnect();
    if (task.gain) task.gain.disconnect();
    if (task.source) {
      task.source.onended = null;
      if (task.started) task.source.stop();
      task.source.disconnect();
    }
    if (task.url) URL.revokeObjectURL(task.url);
    if (task.audio) {
      task.audio.onended = task.audio.onerror = null;
      task.audio.pause();
    }
    task.row.classList.remove('playing');
    task.row.querySelector('.replay').textContent = 'Écouter';
    playing = false;
    if (task.pausedMic) Recorder.resume();
    status();
    nextSpeech();
  }
  async function nextSpeech() {
    if (current || !speech.length) return;
    const task = current = speech.shift();
    task.controller = new AbortController();
    task.timeout = setTimeout(() => task.controller.abort(), 120000);
    function failed() {
      if (current !== task) return;
      warn('Lecture indisponible. Vous pouvez réessayer avec le bouton Écouter.');
      finishSpeech(task);
    }
    try {
      const blob = task.blob ?? await realtime(task.lang, task.lang, task.controller.signal, { text: task.text, speak: true });
      if (current !== task) return;
      clearTimeout(task.timeout);
      task.timeout = setTimeout(failed, 120000);
      if (State.recording && State.duplex) {
        // Use the same Web Audio context for microphone analysis and TTS output.
        const context = State.audioContext;
        let buffer;
        try {
          buffer = await context.decodeAudioData(await blob.arrayBuffer());
        } catch {
          if (current !== task) return;
          // Some browsers support the container only via HTMLAudioElement.
          console.info('[translate-rt] TTS via MediaElementAudioSourceNode');
        }
        if (current !== task) return;
        task.gain = context.createGain();
        task.gain.connect(context.destination);
        if (buffer) {
          task.source = context.createBufferSource();
          task.source.buffer = buffer;
          task.source.connect(task.gain);
          task.source.onended = () => finishSpeech(task);
        }
      }
      if (!task.source) {
        task.url = URL.createObjectURL(blob);
        task.audio = new Audio(task.url);
        task.audio.onended = () => finishSpeech(task);
        task.audio.onerror = failed;
        if (task.gain) {
          task.mediaNode = task.gain.context.createMediaElementSource(task.audio);
          task.mediaNode.connect(task.gain);
        }
      }
      const play = async () => {
        playing = true;
        task.pausedMic = State.recording && !State.duplex;
        if (task.pausedMic) Recorder.pause();
        task.row.classList.add('playing');
        task.row.querySelector('.replay').textContent = 'Arrêter';
        status();
        try {
          if (task.gain?.context.state === 'suspended') await task.gain.context.resume();
          if (current !== task) return;
          if (task.source) {
            task.source.start();
            task.started = true;
          } else await task.audio.play();
        } catch { failed(); }
      };
      await play();
    } catch { failed(); }
  }
  tts.checked = read('ttsEnabled') === 'true';
  tts.onchange = () => {
    save('ttsEnabled', tts.checked);
    if (!tts.checked) cancelSpeech();
  };

  // ── Streaming capture: one WebSocket, small PCM chunks, server-side VAD ──
  const ChunkBytes = 4800; // 100 ms of 24 kHz mono PCM16

  const Recorder = {
    async start() {
      if (State.starting || State.recording || State.closing) return;
      cancelSpeech();
      $('error').hidden = true;
      State.starting = true;
      status();
      try {
        if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorklet) {
          warn('Utilisez un navigateur compatible et une connexion HTTPS pour accéder au micro.');
          return;
        }
        State.stream = await navigator.mediaDevices.getUserMedia({
          audio: { noiseSuppression: true, echoCancellation: true, autoGainControl: true, channelCount: 1 },
        });
        State.stream.getAudioTracks()[0].onended = () => { warn('Micro déconnecté. Vérifiez le périphérique.'); Recorder.stop(); };
        State.duplex = !pauseDuringSpeech.checked;
        const context = State.audioContext = new AudioContext({ sampleRate: 24000 });
        await context.resume();
        await context.audioWorklet.addModule('/static/js/pcm-capture.js');
        const node = State.processor = new AudioWorkletNode(context, 'pcm-capture');
        context.createMediaStreamSource(State.stream).connect(node);
        // Keep the graph alive without routing the mic to the speakers.
        const silent = context.createGain();
        silent.gain.value = 0;
        node.connect(silent).connect(context.destination);
        let queue = [];
        let queued = 0;
        State.resetPCM = () => { queue.length = 0; queued = 0; };
        node.port.onmessage = ({ data }) => {
          if (node !== State.processor || !State.recording || State.muted) return;
          queue.push(new Uint8Array(data.buffer));
          queued += data.byteLength;
          while (queued >= ChunkBytes) {
            const chunk = new Uint8Array(ChunkBytes);
            let off = 0;
            while (off < ChunkBytes && queue.length) {
              const head = queue[0];
              const used = Math.min(ChunkBytes - off, head.length);
              chunk.set(head.subarray(0, used), off);
              off += used;
              if (used === head.length) queue.shift();
              else queue[0] = head.subarray(used);
            }
            queued -= off;
            sendChunk(chunk);
          }
        };
        await Recorder.openSocket();
        State.recording = true;
        State.muted = false;
      } catch (error) {
        Recorder.release();
        warn(error.name === 'NotAllowedError'
          ? 'Accès refusé. Autorisez le microphone dans les paramètres du navigateur.'
          : 'Micro indisponible. Vérifiez sa connexion et les autorisations du navigateur.');
      } finally {
        State.starting = false;
        status();
      }
    },
    openSocket() {
      return new Promise((resolve, reject) => {
        const url = new URL('/v1/realtime', location.href);
        url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const socket = State.socket = new WebSocket(url);
        const timer = setTimeout(() => { if (socket.readyState === WebSocket.CONNECTING) { socket.close(); reject(new Error('Connexion temps réel impossible.')); } }, 15000);
        socket.onopen = () => {
          clearTimeout(timer);
          socket.send(JSON.stringify({ type: 'session.update', session: {
            source_language: primary, target_language: target,
            input_audio_format: 'pcm16', output_audio_format: 'pcm16', sr: 24000,
            turn_detection: { type: 'server_vad', silence_duration_ms: 600, prefix_padding_ms: 300 },
            modalities: ['text', 'audio'], auto_response: true,
          } }));
          resolve();
        };
        socket.onerror = () => { clearTimeout(timer); reject(new Error('Connexion temps réel impossible.')); };
        socket.onmessage = ({ data }) => { try { handleEvent(JSON.parse(data)); } catch { warn('Réponse temps réel illisible.'); } };
        socket.onclose = () => { if (State.recording) { warn('Connexion temps réel fermée. Redémarrez le micro.'); Recorder.stop(); } };
      });
    },
    release() {
      clearTimeout(State.resumeTimer);
      State.resetPCM = null;
      State.socket?.close();
      State.socket = State.processor = null;
      State.stream?.getTracks().forEach(track => { track.onended = null; track.stop(); });
      State.audioContext?.close().catch(() => {});
      State.stream = State.audioContext = null;
    },
    stop() {
      if (!State.recording && !State.closing) { Recorder.release(); status(); return; }
      State.recording = false;
      State.muted = true;
      cancelSpeech();
      const socket = State.socket;
      if (socket?.readyState === WebSocket.OPEN) {
        State.closing = true;
        status();
        // Flush any trailing speech, then wait for the last response.
        socket.send(JSON.stringify({ type: 'input_audio_buffer.commit' }));
        setTimeout(() => { State.closing = false; Recorder.release(); status(); }, 30000);
      } else Recorder.release();
      status();
    },
    pause() {
      clearTimeout(State.resumeTimer);
      State.muted = true;
      State.resetPCM?.();
      State.stream?.getAudioTracks().forEach(track => { track.enabled = false; });
    },
    resume() {
      clearTimeout(State.resumeTimer);
      if (!State.recording) return;
      // Cover speaker/output latency and room reflections, including on cancellation.
      const tail = 350 + 1000 * (State.audioContext?.outputLatency || 0);
      State.resumeTimer = setTimeout(() => {
        if (!State.recording) return;
        State.stream?.getAudioTracks().forEach(track => { track.enabled = true; });
        State.muted = false;
        status();
      }, tail);
    },
  };

  function sendChunk(bytes) {
    const socket = State.socket;
    if (socket?.readyState !== WebSocket.OPEN) return;
    let binary = '';
    for (let i = 0; i < bytes.length; i += 8192) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    }
    socket.send(JSON.stringify({ type: 'input_audio_buffer.append', audio: btoa(binary) }));
  }

  function child(parent, tag, text, className) {
    const element = document.createElement(tag);
    element.textContent = text;
    if (className) element.className = className;
    parent.appendChild(element);
    return element;
  }
  const nearBottom = () => log.scrollHeight - log.clientHeight - log.scrollTop < 36;
  $('latest').onclick = () => { log.scrollTop = log.scrollHeight; $('latest').hidden = true; };
  log.onscroll = () => { if (nearBottom()) $('latest').hidden = true; };

  // ── Server events drive rendering; the socket is sequential per connection ──
  let activeLine = null;   // row currently awaiting its translation
  let audioParts = [];

  function handleEvent(e) {
    switch (e.type) {
      case 'session.created':
      case 'session.updated':
        break;
      case 'input_audio_buffer.speech_started':
        // Barging: speech over playback stops the audio and frees the mic.
        if (playing) cancelSpeech();
        $('status').textContent = 'Parole détectée…';
        break;
      case 'conversation.item.input_audio_transcription.completed':
        activeLine = renderLine(e.transcript, e.language);
        break;
      case 'response.output_text.delta':
        if (activeLine) activeLine.setText(e.delta ?? e.text ?? '');
        break;
      case 'response.output_text.done':
        if (activeLine) activeLine.setText(e.text);
        break;
      case 'response.audio.delta':
        audioParts.push(Uint8Array.from(atob(e.delta), c => c.charCodeAt(0)));
        break;
      case 'response.cancelled':
        audioParts = [];
        status();
        break;
      case 'response.done':
        if (tts.checked && audioParts.length) {
          speech.push({ blob: wavBlob(audioParts), lang: activeLine?.lang || target, row: activeLine?.row });
          nextSpeech();
        }
        audioParts = [];
        activeLine = null;
        status();
        break;
      case 'error': case 'response.error':
        warn(e.error?.message || 'Erreur de transcription ou de traduction.');
        break;
    }
  }

  // One row per server turn: source text, then the translation as it arrives.
  function renderLine(original, source) {
    const src = (source || primary).split('-')[0];
    const output = src === primary ? target : primary;
    const follow = nearBottom();
    const row = document.createElement('article');
    row.className = output === target ? 'message outgoing' : 'message';
    const meta = child(row, 'div', '', 'meta');
    const label = child(meta, 'span', '');
    label.textContent = src.toUpperCase() + ' · Traduction…';
    const text = child(row, 'p', original, 'text');
    text.lang = src;
    text.dir = 'auto';
    const entry = { speaker: '', translated: original, original, phrase: original,
      timestamp: new Date().toISOString(), source: src, output };
    history.push(entry);
    if (history.length > 5000) history.shift();
    const copy = child(meta, 'button', 'Copier');
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(entry.translated);
        copy.textContent = 'Copié';
        setTimeout(() => { copy.textContent = 'Copier'; }, 1600);
      } catch { warn('Copie indisponible. Sélectionnez le texte pour le copier.'); }
    };
    const replay = child(meta, 'button', 'Écouter', 'replay');
    replay.onclick = () => {
      if (State.starting) return;
      if (current?.row === row) { cancelSpeech(); return; }
      cancelSpeech();
      speech.push({ text: entry.translated, lang: output, row });
      nextSpeech();
    };
    $('empty').hidden = true;
    if (log.childElementCount >= 300) log.firstElementChild.remove();
    log.appendChild(row);
    if (follow) $('latest').onclick();
    else $('latest').hidden = false;
    return {
      row, lang: output,
      setText(value) {
        if (!value || value === original) return;
        entry.translated = value;
        entry.phrase = value + ' (' + original + ')';
        label.textContent = src.toUpperCase() + ' → ' + output.toUpperCase();
        text.textContent = value;
        text.lang = output;
      },
    };
  }

  $('clear').onclick = () => {
    if (history.length && !confirm('Effacer la conversation et son historique d’export ?')) return;
    cancelSpeech();
    audioParts = [];
    activeLine = null;
    log.replaceChildren();
    history.length = 0;
    voices.clear();
    nextVoice = 1;
    $('empty').hidden = false;
    $('latest').hidden = $('error').hidden = true;
    $('preferences').close();
    status();
  };
  $('saveLogButton').onclick = () => {
    const blob = new Blob([JSON.stringify(history, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'transcription-' + Date.now() + '.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  mic.onclick = () => State.recording ? Recorder.stop() : Recorder.start();
  window.addEventListener('offline', () => warn('Connexion interrompue. Vérifiez votre réseau.'));
  updatePair();
  appearance();
  status();
})();
