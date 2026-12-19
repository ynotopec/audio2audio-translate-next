# Audio2Audio Translate Next

Traduction vocale auto-hébergée : microphone ou fichier audio → transcription → traduction → voix de synthèse.

Le service associe **Nemotron 3.5 ASR**, **ai-flash** et **OmniVoice**, avec une interface web et des API REST et WebSocket. ASR et synthèse restent sur le serveur. Avec `LLM_API_KEY`, le texte transcrit est transmis à `api-llm-custom` ; MarianMT reste le secours local.

## Fonctionnement

| Étape | Implémentation |
| --- | --- |
| Reconnaissance vocale | `nvidia/nemotron-3.5-asr-streaming-0.6b`, via NeMo |
| Traduction | `ai-flash` via `/chat/completions`, secours `Helsinki-NLP/opus-mt-*` via MarianMT ; paire directe ou passage par l’anglais |
| Synthèse vocale | `k2-fsa/OmniVoice`, sortie PCM16 mono (WAV en REST) à 24 kHz |
| Serveur | FastAPI / Uvicorn, port `8741` |
| Interface | HTML / JavaScript, MediaRecorder et Web Audio |

Le front [translate-rt](https://github.com/ynotopec/translate-rt/tree/7a03ed1) détecte la parole côté navigateur. Il envoie chaque segment après une pause ou 6,5 s de parole. Le serveur conserve le contexte de l’encodeur ASR sur le segment. Les files du navigateur ordonnent les réponses, regroupent les phrases et évitent de relire un écho.

La latence totale comprend donc la détection de fin de parole, la traduction et la synthèse ; elle ne correspond pas à la seule latence de l’ASR.

## Installation

### Prérequis

- Linux avec Python **3.12**, `venv` et Git.
- Un GPU NVIDIA avec un pilote compatible avec les roues CUDA choisies est recommandé. Le code prévoit un repli CPU, sans garantie de performances en temps réel.
- Un accès aux dépôts de paquets et à Hugging Face pour télécharger les dépendances et les modèles. Prévoir de l’espace disque et de la mémoire pour l’ASR, le TTS et plusieurs modèles MarianMT.
- Un navigateur prenant en charge `getUserMedia`, Web Audio et AudioWorklet.

Les versions de référence sont consignées dans [backend/requirements.txt](backend/requirements.txt) et [AGENTS.md](AGENTS.md) : Python 3.12, PyTorch 2.14.1 avec CUDA 13.0, torchaudio 2.11.0, NeMo 3.0.0, Transformers 5.19.0 et OmniVoice 0.2.1. Leur disponibilité dépend de la plateforme et de l’index de paquets utilisé.

### Préparer l’environnement

`run.sh` utilise un environnement virtuel à un emplacement fixe :

```bash
git clone https://github.com/ynotopec/audio2audio-translate-next.git
cd audio2audio-translate-next

python3.12 -m venv "$HOME/venv/audio2audio-translate-next-py312"
source "$HOME/venv/audio2audio-translate-next-py312/bin/activate"
python -m pip install --upgrade pip

# Installer PyTorch et torchaudio avant les autres dépendances.
# Commande de référence du dépôt pour CUDA 13.0 :
python -m pip install torch==2.14.1 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130

python -m pip install -r backend/requirements.txt

# Dépendances utilisées par les formulaires FastAPI et les modèles MarianMT,
# qui ne sont pas explicitement listées dans requirements.txt :
python -m pip install python-multipart sentencepiece sacremoses accelerate

python -m pip check
```

Si les roues PyTorch ne sont pas disponibles pour votre architecture, adapter leur installation à la plateforme avant d’installer les autres dépendances. Ces commandes reprennent la configuration du dépôt ; elles ne constituent pas une validation sur toutes les architectures.

### Démarrer

Depuis la racine du dépôt :

```bash
./run.sh
```

Le serveur écoute sur `0.0.0.0:8741`. Au démarrage, il charge l’ASR, six modèles de traduction pour les échanges anglais ↔ français / allemand / espagnol, puis OmniVoice. Le premier démarrage peut prendre du temps en raison des téléchargements ; les autres paires de traduction sont chargées à la demande.

- Interface : [http://localhost:8741/](http://localhost:8741/)
- Documentation REST : [http://localhost:8741/docs](http://localhost:8741/docs)
- État : [http://localhost:8741/health](http://localhost:8741/health)

```bash
curl --fail http://localhost:8741/health
```

Pour choisir un autre port, lancer Uvicorn depuis la racine avec le même environnement :

```bash
"$HOME/venv/audio2audio-translate-next-py312/bin/python3" -m uvicorn \
  backend.main:app --host 127.0.0.1 --port 8742
```

`server.py` est une entrée alternative utilisant l’interpréteur Python courant ; `run.sh` reste l’entrée recommandée.

## Utilisation dans le navigateur

1. Ouvrir l’interface et choisir les langues source et cible.
2. Cliquer sur le microphone et autoriser la capture.
3. Parler, puis laisser une courte pause pour obtenir la traduction audio.
4. Cliquer de nouveau pour arrêter.

Pour accéder au microphone depuis une autre machine, servir l’interface en **HTTPS** et transmettre les connexions WebSocket via **WSS**. L’accès local via `localhost` peut utiliser HTTP.

Cocher **Lecture vocale** pour écouter automatiquement les traductions pendant la capture. Par défaut, le mode anti-écho coupe le micro pendant la lecture puis pendant 350 ms plus la latence de sortie signalée. Avec un casque, décochez cette option avant de démarrer pour parler pendant la lecture. La diarisation n’est pas disponible.

## WebSocket `/v1/realtime`

Sous-ensemble du [protocole api-realtime-ai](https://github.com/ynotopec/api-realtime-ai/tree/32afc4c), implémenté sur ce serveur. Le micro envoie des blocs de 100 ms avec `turn_detection: {"type":"server_vad","silence_duration_ms":600,"prefix_padding_ms":300}`. WebRTC VAD signale `input_audio_buffer.speech_started` puis `input_audio_buffer.speech_stopped` et déclenche automatiquement le commit. Pour moins de 750 ms de voix, le seuil de silence est porté à au moins 1 050 ms pour éviter de couper un mot introductif. Nemotron décode à la fin du tour. Le serveur fixe la direction dans le prompt système ; `session.instructions` ajoute des préférences de traduction (1 000 caractères maximum). Pas de transcription partielle sur cette route.

En mode `server_vad`, une nouvelle prise de parole annule la réponse en cours : le serveur envoie `response.cancelled` (barging) et le client arrête la lecture immédiatement. L'événement `response.cancel` produit le même effet à la demande. Le calcul déjà lancé côté serveur (LLM, synthèse) s'achève en tâche de fond et son résultat est jeté. Fermer la connexion arrête la réception, pas une inférence déjà lancée.

1. Attendre `session.created`. Envoyer `{"type":"session.update","session":{"source_language":"fr","target_language":"en","turn_detection":{"type":"none"},"modalities":["text","audio"]}}`. Les deux langues et `auto_response` sont des extensions. Attendre `session.updated`.
2. Envoyer `input_audio_buffer.append` (`audio` = PCM16 little endian mono 24 kHz en base64, 100 ms par message conseillé), puis, en mode `none`, `input_audio_buffer.commit` (100 ms à 25 s). `input_audio_buffer.clear` vide le tampon.
3. Lire `conversation.item.input_audio_transcription.completed` (`transcript`, `language`). Si la langue détectée diffère de la première, traduire vers la première. Par défaut, le commit lance la réponse ; avec `auto_response: false`, envoyer `response.create` explicitement.
4. Lire `response.output_text.done` puis `response.audio.delta` (PCM16 base64), `response.audio.done` et `response.done`. Les deltas audio sont émis **après** synthèse. Pour du texte seul, demander `["text"]`.
5. Le front sépare reconnaissance, traduction et lecture pour recomposer les phrases. Les deux dernières utilisent `conversation.item.create` (message utilisateur `input_text`) puis `response.create`. Pour lire sans traduire, indiquer deux langues identiques.

## Déploiement Kubernetes GPU (ARM64)

Le moteur et le front tournent ensemble derrière la passerelle. Prérequis : un GPU NVIDIA disponible, une classe de stockage par défaut, le venv Python autonome 3.12 ARM64 décrit ci-dessus et les poids en cache (Nemotron, OmniVoice et six directions MarianMT depuis/vers l’anglais). Définir `NAMESPACE` et `HOST` dans l’environnement. Utiliser uniquement des dépendances de confiance : `seed.sh` transfère le runtime, les bibliothèques et les snapshots sélectionnés dans un PVC de 24 Gio, pas les identifiants Hugging Face. Le pod de préparation réserve temporairement le GPU ; ne pas relancer cette étape sur un moteur actif.

```bash
bash deploy/seed.sh  # première installation uniquement
# Une seule fois : fichier privé contenant la clé api-llm-custom sans saut de ligne
kubectl -n "$NAMESPACE" create secret generic audio2audio-translate-next-llm --from-file=api-key="$KEY_FILE"
bash deploy/gpu.sh   # également pour mettre à jour le code suivi par Git
kubectl -n "$NAMESPACE" logs deploy/audio2audio-translate-next-gpu | grep 'Verified CUDA models'
unset BIND_IP
bash deploy/gateway.sh
curl -fsS "https://$HOST/health"
python tests/roundtrip.py "wss://$HOST/v1/realtime" parole.wav --audio
```

Le moteur monte le PVC en lecture seule. La stratégie Recreate interrompt les sessions lors des mises à jour du moteur. Pour revenir au CPU, réactiver le service ci-dessous et réappliquer la passerelle avec son `BIND_IP`. La passerelle publique ne requiert pas d’authentification.

## Alternative CPU : service système + passerelle Kubernetes

Depuis `~/work/audio2audio-translate-next`, préparer le venv et remplir le cache en lançant `./run.sh` une première fois, puis arrêter cette instance. Le service fourni fonctionne sur CPU hors ligne. Définir `BIND_IP` (IP privée accessible aux pods), `HOST` (nom DNS) et `NAMESPACE`. Restreindre le port 8741 au réseau de confiance. La passerelle est publique, sans authentification ; elle expose uniquement le front, `/health` et `/v1/realtime`.

```bash
mkdir -p ~/.config/systemd/user
printf 'BIND_IP=%s\nPRELOADED_ONLY=1\n' "$BIND_IP" > ~/.config/audio2audio-translate-next.env
cp deploy/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now audio2audio-translate-next
# Après modification du backend : systemctl --user restart audio2audio-translate-next
curl --fail "http://$BIND_IP:8741/health"
BIND_IP="$BIND_IP" HOST="$HOST" NAMESPACE="$NAMESPACE" bash deploy/gateway.sh
python tests/roundtrip.py "wss://$HOST/v1/realtime" parole.wav --audio
# Playwright + Chromium, WAV avec parole puis silence :
python tests/browser.py "https://$HOST" micro.wav
```

## API REST : traduire un fichier

`POST /api/translate` attend un formulaire `multipart/form-data` :

| Champ | Type | Défaut | Description |
| --- | --- | --- | --- |
| `file` | fichier, obligatoire | — | Audio lisible par SoundFile ; WAV recommandé |
| `src_lang` | texte | `auto` | Locale source, par exemple `en-US` ou `fr-FR` |
| `tgt_lang` | texte | `fr-FR` | Locale cible |

**Les langues doivent être envoyées comme champs de formulaire, pas comme paramètres d’URL.**

```bash
curl --fail-with-body --show-error \
  http://localhost:8741/api/translate \
  -F "file=@input.wav" \
  -F "src_lang=en-US" \
  -F "tgt_lang=fr-FR" \
  --output translated.wav
```

L’entrée est convertie en mono et rééchantillonnée à 16 kHz si nécessaire. La réponse réussie est un fichier `audio/wav` PCM 16 bits à 24 kHz. La limite par défaut est de **50 Mio** ; un dépassement renvoie HTTP `413`.

Avec `src_lang=auto`, le serveur utilise la langue indiquée par la transcription ASR, avec un repli sur `en-US` si cette indication est absente. Une langue explicite sert à choisir la paire de traduction ; elle ne force pas la langue du décodeur ASR dans l’implémentation actuelle.

## API WebSocket : audio en direct

Ouvrir `/ws/translate`, puis envoyer un message JSON de configuration :

```json
{
  "src_lang": "auto",
  "tgt_lang": "fr-FR",
  "sample_rate": 16000
}
```

Envoyer ensuite des messages binaires contenant du **PCM signé 16 bits, mono, little-endian**, sans en-tête WAV. `sample_rate` décrit la fréquence réelle de la capture ; le serveur rééchantillonne vers 16 kHz.

| Message reçu | Contenu |
| --- | --- |
| JSON `{"type":"transcript","text":"…"}` | Transcription partielle ou finale |
| JSON `{"type":"translated","text":"…"}` | Traduction de l’énoncé final |
| Binaire | Fichier WAV complet de la voix synthétisée |
| JSON `{"type":"error","detail":"…"}` | Erreur signalée, par exemple TTS indisponible |

Pour terminer, envoyer `{"command":"stop"}` et laisser la connexion ouverte pour recevoir les dernières réponses. Le protocole ne distingue pas les transcriptions partielles et finales par un champ dédié.

## Configuration

Exporter les variables avant le lancement, ou les préfixer à la commande. **Aucun fichier `.env` n’est chargé automatiquement.**

| Variable | Défaut | Effet |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | `0` via `run.sh` | GPU visible par le processus |
| `TTS_BACKEND` | `omnivoice` | Seul moteur TTS accepté actuellement |
| `TTS_VOICE` | `female, moderate pitch` | Mots-clés anglais OmniVoice pour créer la voix de référence |
| `TTS_VOICE_SEED` | `1234` | Graine de création des références vocales |
| `MAX_UPLOAD_MB` | `50` | Taille maximale des fichiers reçus, en Mio |

Exemple :

```bash
TTS_VOICE="male, moderate pitch" TTS_VOICE_SEED=42 MAX_UPLOAD_MB=25 ./run.sh
```

`TTS_VOICE` accepte le vocabulaire strict d’OmniVoice, pas une instruction libre. Le fichier [backend/tts_engine_qwen.py](backend/tts_engine_qwen.py) est conservé comme ancien moteur : son besoin de Transformers 4.57.3 est incompatible avec l’environnement OmniVoice, et `TTS_BACKEND=qwen` empêche le démarrage.

## Langues et limites actuelles

- Le front propose français, anglais, allemand et espagnol. En secours MarianMT avec `PRELOADED_ONLY=1`, les traductions entre deux langues autres que l’anglais passent par les modèles anglais préchargés. Les autres locales déclarées par `/health` ne garantissent pas la disponibilité des poids hors ligne.
- `/ws/translate` et les routes REST historiques restent disponibles directement sur le moteur, hors passerelle.
- Les textes sont tronqués à 512 tokens à l’entrée de chaque modèle MarianMT. Les longs fichiers ne sont pas découpés en énoncés par l’API REST.
- Le service ne fournit pas d’authentification et autorise toutes les origines CORS. Pour une exposition réseau, placer le service derrière un reverse proxy avec TLS et contrôle d’accès.

## Dépannage

| Symptôme | Vérification |
| --- | --- |
| `No module named nemo` | Installer `backend/requirements.txt` dans le venv utilisé par `run.sh` |
| Erreur liée aux formulaires FastAPI | Installer `python-multipart` dans ce même venv |
| Erreur de tokenizer MarianMT ou de `device_map` | Vérifier `sentencepiece`, `sacremoses` et `accelerate` |
| Pas d’accès au microphone à distance | Utiliser HTTPS, autoriser le microphone et vérifier le support AudioWorklet |
| Échec WebSocket derrière un proxy | Transmettre `/ws/translate` avec les en-têtes de mise à niveau WebSocket |
| Texte inchangé après traduction | Vérifier la disponibilité des modèles de la paire ou du pivot anglais |
| Mémoire GPU insuffisante | Libérer de la mémoire ; les chargements ASR et TTS réessaient jusqu’à six fois en cas de manque de mémoire |
| Erreur avec `TTS_BACKEND=qwen` | Supprimer la variable ou choisir `omnivoice` |

## Sources et licence

- [Serveur et API](backend/main.py)
- [ASR en streaming](backend/streaming_asr.py)
- [Paires de traduction](backend/translation.py)
- [Synthèse et voix de référence](backend/tts_engine.py)
- [Interface web](static/index.html)

Projet distribué sous [licence MIT](LICENSE).
