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

Für das Modell aus dem Hauptlauf, nach dem Instruct-Tuning:

```bash
uv run python -m infm_sota2 serve \
  --config configs/instruct-hauptlauf.toml \
  --checkpoint instruct-hauptlauf-gpus8.pth
```

Ohne GPU läuft die API auf der CPU, mit `--device cpu` oder `--device cuda:0`
lässt sich das erzwingen. Auf einer GPU ab Ampere, etwa RTX 30xx, A100 oder
L40S, rechnet sie in bfloat16, sonst in float32. `--dtype float32` oder
`--dtype bfloat16` legt das fest. Weitere Optionen:

- `--host`, Standard `127.0.0.1`. Mit `0.0.0.0` nimmt die API auch Anfragen von
  anderen Rechnern an, ohne Anmeldung.
- `--port`, Standard `8000`.
- `--model-name`, die Modell-ID in der API. Ohne gilt `name` aus der TOML.
- `--max-tokens`, die höchste Antwortlänge für Anfragen ohne `max_tokens`.
  Ohne die Option antwortet das Modell bis zum EOT-Token oder bis der Kontext
  voll ist.

Der Dateiname des Checkpoints ist in den Beispielen ein Platzhalter für den
eigenen Lauf aus `checkpoints/`.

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
| `max_tokens`, `max_completion_tokens` | Höchstens ein Feld, sonst 400. Ohne beide gilt `--max-tokens`, sonst bis der Kontext voll ist |
| `stop` | Text oder Liste von Texten |
| `seed` | Gleicher Seed, gleiche Ausgabe auf demselben Gerät |
| `stream` | `true` für Server-Sent Events |
| `stream_options` | `{"include_usage": true}` hängt am Ende einen Usage-Chunk an |
| `n` | nur `1` |

Alles andere, was nicht zu einfachen Textanfragen gehört, wird abgelehnt:
Bilder im `content`, Werkzeuge (`tools`), `logprobs` und `n > 1` liefern einen
400er im Fehlerformat von OpenAI.

## Prompt und Grenzen

Die Nachrichten werden Token für Token so formatiert wie beim
Instruction-Tuning, mit `format_conversation` aus `instruct.py`:

```
### System:
…

### User:
…

### Assistant:
…<|endoftext|>

### User:
…

### Assistant:
```

- Nach jeder früheren Antwort steht das EOT-Token, wie im Training. Endet die
  Anfrage mit einer Assistant-Nachricht, setzt das Modell sie fort, ohne EOT
  dahinter.
- Jedes Stück wird einzeln tokenisiert, wie im Training. Am Stück würde `\n\n`
  vor `###` zu zwei Tokens statt einem.
- `<|endoftext|>` im Text einer Nachricht bleibt normaler Text.

Der Prompt wird links gekürzt, wenn er länger als der Kontext des Modells ist.
`usage.prompt_tokens` zählt die tatsächlich verarbeiteten Tokens. Die Antwort
endet am EOT-Token, an einem Stop-Text, bei `max_tokens` oder spätestens, wenn
der Kontext voll ist. In den letzten beiden Fällen ist `finish_reason`
`"length"`. EOT und Stop-Text erscheinen nicht im Text. `max_new_tokens` aus
`[generation]` in der TOML gilt nur für die Beispiele im Report, nicht für die
API.

## Geschwindigkeit

Mit `GPTModelV3` erzeugt die API Text mit KV-Cache: Der Prompt geht einmal durch
das Modell, danach nur noch jedes neue Token. `GPTModel` und `GPTModelV2`
rechnen pro Token den ganzen Kontext neu, ihre Zeit pro Token wächst deshalb mit
der Länge des Gesprächs.

Gemessen am 24.12.2026 mit der Architektur des Hauptlaufs auf 4 CPU-Kernen,
200 Tokens Prompt, float32: 231 ms pro Token mit Cache, 1874 ms ohne. Die Tokens
waren dieselben. bfloat16 war auf dieser CPU nicht schneller (240 ms), deshalb
bleibt die CPU bei float32. Die RoPE-Tabellen bleiben immer float32 wie im
Training.

Die API bearbeitet immer nur eine Anfrage, weitere warten.

## Tests

```bash
uv run python -m unittest tests.test_api tests.test_serve -v
```

Die Tests starten die App über `httpx2.ASGITransport` und schicken echte
Anfragen durch die offizielle `openai`-Bibliothek, inklusive Streaming und
Fehlerfällen. Den KV-Cache prüfen `KVCacheTest` in `tests/test_model.py` und
`CachedGenerateTest` in `tests/test_report.py` gegen die Rechnung ohne Cache.
