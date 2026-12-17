# Chat-API

Die API bildet `POST /v1/chat/completions` im Stil von OpenAI nach. Damit lässt
sich das trainierte Modell mit der offiziellen `openai`-Bibliothek oder einer
Chat-Oberfläche benutzen, ohne dass dort etwas anderes als die `base_url`
eingestellt wird.

Unterstützt werden nur reine Textanfragen. Bilder, Werkzeuge und eine Anmeldung
gibt es bewusst nicht; der `Authorization`-Header wird ignoriert. `stream: true`
liefert Server-Sent Events.

## Starten

Der Checkpoint enthält nur Gewichte und einfache Metadaten. Modellklasse und
Architektur kommen deshalb aus derselben TOML-Datei wie beim Training:

```bash
uv run python -m infm_sota2 serve \
  --config configs/smoltalk-small-pretrained.toml \
  --checkpoint checkpoints/smoltalk-small-pretrained-gpus1.pth
```

Ohne GPU läuft die API auf der CPU, mit `--device cpu` oder `--device cuda:0`
lässt sich das erzwingen. Weitere Optionen sind `--host` (Standard
`127.0.0.1`), `--port` (Standard `8000`) und `--model-name`, die Modell-ID in
der API. Ohne `--model-name` gilt `name` aus der TOML. Der Dateiname des
Checkpoints ist in den Beispielen ein Platzhalter für den eigenen Lauf aus
`checkpoints/`.

Für einen schnellen Test reicht der Smoke-Checkpoint:

```bash
uv run python -m infm_sota2 serve \
  --config configs/smoke-cpu.toml \
  --checkpoint checkpoints/smoke-cpu-gpus1.pth
```

Die Dokumentation der laufenden API steht unter <http://127.0.0.1:8000/docs>.

## Mit der OpenAI-Bibliothek

Die Bibliothek gehört nur zu den Entwicklungsabhängigkeiten:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="egal")

answer = client.chat.completions.create(
    model="smoltalk-small-pretrained",
    messages=[{"role": "user", "content": "Explain what a token is."}],
    max_tokens=80,
)
print(answer.choices[0].message.content)
```

Streaming funktioniert genauso wie bei OpenAI:

```python
stream = client.chat.completions.create(
    model="smoltalk-small-pretrained",
    messages=[{"role": "user", "content": "Explain what a token is."}],
    max_tokens=80,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

Ohne SDK geht es auch mit `curl`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smoltalk-small-pretrained",
    "messages": [{"role": "user", "content": "Explain what a token is."}],
    "max_tokens": 80
  }'
```

## Endpunkte

| Methode | Pfad | Inhalt |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat, mit oder ohne Streaming |
| `GET` | `/v1/models` | Liste mit dem einen ausgelieferten Modell |
| `GET` | `/v1/models/{id}` | Modell-ID, sonst 404 |
| `GET` | `/health` | `{"status": "ok"}` |

Anfragen dürfen diese Felder enthalten:

| Feld | Bedeutung |
|---|---|
| `model` | Pflichtfeld, der Wert wird nicht geprüft |
| `messages` | Liste aus `{role, content}`; Rollen `system`, `user`, `assistant` und `developer` (wird zu `System`), `content` nur als Text |
| `temperature`, `top_p` | Sampling; Standard aus `[generation]`, `top_p` ist `1.0` |
| `top_k` | Zusatzfeld außerhalb des OpenAI-Standards |
| `max_tokens`, `max_completion_tokens` | Höchstens ein Feld; sonst 400 |
| `stop` | Text oder Liste von Texten |
| `seed` | Gleicher Seed, gleiche Ausgabe auf demselben Gerät |
| `stream` | `true` für Server-Sent Events |
| `stream_options` | `{"include_usage": true}` hängt am Ende einen Usage-Chunk an |
| `n` | nur `1` |

Alles andere, was nicht zu einfachen Textanfragen gehört, wird abgelehnt:
Bilder im `content`, Werkzeuge (`tools`), `logprobs` und `n > 1` liefern einen
400er im Fehlerformat von OpenAI.

## Prompt und Grenzen

Die Nachrichten werden wie beim Instruction-Tuning formatiert:

```
### System:
…

### User:
…

### Assistant:
```

Der Prompt wird links gekürzt, wenn er länger als der Kontext des Modells ist.
`usage.prompt_tokens` zählt die tatsächlich verarbeiteten Tokens. Die Antwort
endet am EOT-Token, an einem Stop-Text oder bei `max_tokens`
(`finish_reason` ist dann `"length"`). EOT und Stop-Text erscheinen nicht im
Text.

Die Generierung läuft Token für Token ohne KV-Cache und immer nur eine Anfrage
gleichzeitig. Auf der CPU dauert eine Antwort deshalb spürbar länger als auf
der GPU.

## Tests

```bash
uv run python -m unittest tests.test_api tests.test_serve -v
```

Die Tests starten die App über `httpx2.ASGITransport` und schicken echte
Anfragen durch die offizielle `openai`-Bibliothek, inklusive Streaming und
Fehlerfällen.
