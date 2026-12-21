# Hauptlauf: Umsetzungsplan

> **Für den umsetzenden Agenten:** Erst den Entwurf und die Anleitung lesen, beide unten verlinkt. Dann Task für Task in dieser Reihenfolge umsetzen, Tests zuerst, nach jedem Task ein Commit. Mit den Superpowers-Skills geht das über superpowers:subagent-driven-development oder superpowers:executing-plans. Die Schritte haben Checkboxen (`- [ ]`) zum Abhaken. Weicht der Code vom Entwurf ab, wird der Entwurf mit angepasst.

**Goal:** Ein `sbatch`-Befehl trainiert ein Qwen3-artiges Modell mit 1 Mrd. Parametern auf FineWeb-Edu und DCLM über mehrere Slurm-Jobs, mit Pause, Fortsetzen und Instruct-Tuning ab dem eigenen Checkpoint.

**Architecture:** Neue Modellklasse `GPTModelV3` in `model.py`. Neues Modul `tokens.py` schreibt Parquet als `uint16`-Token-Dateien und liest Fenster per Memory-Map. Neues Modul `pretrain.py` hat eine eigene Config, eine schrittbasierte Schleife mit WSD-Lernrate, Checkpoint und Fortsetzen. `slurm/pretrain.sbatch` schickt nach einer sauberen Pause den Nachfolger ab. Das Instruct-Tuning bleibt auf `train.run()` und bekommt `--init`.

**Tech Stack:** Python 3.12, PyTorch 2.14.1 (DDP, `torch.compile`, SDPA mit `enable_gqa`, `nn.RMSNorm`), tiktoken GPT-2, PyArrow, wandb 0.28.1, Bash und Slurm, unittest.

**Spec:** [docs/plans/2026-12-19-hauptlauf-design.md](2026-12-19-hauptlauf-design.md), Anleitung [docs/hauptlauf.md](../hauptlauf.md)

## Global Constraints

- Keine neue Abhängigkeit, auch nicht `numpy` direkt. torch 2.14.1, tiktoken 0.14.0 und wandb 0.28.1 bleiben fest.
- Keine Defaults für Hyperparameter. Jeder Wert steht in der TOML-Datei.
- `train()` in `loop.py` bleibt frei von W&B.
- Tests laufen auf der CPU in Sekunden. Lange Tests bekommen `@slow` aus `tests/helpers.py`.
- Bestehende Configs in `configs/` laden weiter und rechnen wie bisher. `GPTModel` und `GPTModelV2` bleiben unverändert.
- Keine Namen, Mail-Adressen oder Pfade einer Person in `slurm/` und `configs/`. Das prüft `test_scripts_name_nobody`, auch auf `@`.
- Jede `srun`-Zeile hat `--kill-on-bad-exit=1`.
- Docstrings und Kommentare auf Deutsch, Fehlermeldungen auf Englisch, Log-Zeilen für die Gruppe auf Deutsch, wie im übrigen Code.
- Git: Commits ohne `Co-Authored-By`- und ohne Session-Zeilen. Gearbeitet wird auf `feature/hauptlauf`, gemergt per Pull Request mit Merge-Commit.
- Prüfen vor jedem Commit (macht auch der Hook): `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run python -m unittest discover -s tests -p 'test*.py'`.

## Review Focus

1. `--tokens` kleiner als die schon gesehenen Tokens: Der Start bricht mit einer klaren Meldung ab, `last.pt` bleibt unverändert. Test in Task 7.
2. Neustart ohne `--resume auto`, während `last.pt` schon da ist: Der Start bricht ab, statt den Stand zu überschreiben. Test in Task 7.
3. Parquet-Zeilen mit leerem Text oder `None`: kein Absturz. Leerer Text ergibt nur `<|endoftext|>`, `None` wird übersprungen. Test in Task 3.
4. `batch_size` nicht teilbar durch `micro_batch_size · GPUs`, etwa nach `--micro-batch-size 6`: Abbruch vor dem ersten Schritt mit den drei Zahlen. Test in Task 6.
5. Übrig gebliebenes `last.pt.tmp` nach einem Abbruch beim Schreiben: Fortsetzen nimmt `last.pt` und überschreibt die Temp-Datei später. Test in Task 7.

---

### Task 1: Modell `GPTModelV3`

**Files:**
- Modify: `src/infm_sota2/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `V3_CONFIG_TYPES: dict[str, type]` = `{"vocab_size": int, "context_length": int, "emb_dim": int, "n_layers": int, "n_heads": int, "n_kv_heads": int, "head_dim": int, "ffn_dim": int, "rope_theta": float}`
  - `rope_tables(head_dim: int, context_length: int, theta: float) -> tuple[Tensor, Tensor]`: `cos` und `sin`, Form `(context_length, head_dim)`
  - `apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor`: `x` hat die Form `(batch, heads, tokens, head_dim)`
  - `class GPTModelV3(nn.Module)` mit `__init__(self, cfg: dict[str, Any])`, `forward(in_idx: Tensor) -> Tensor` und den Attributen `tok_emb`, `trf_blocks` (`nn.ModuleList`), `final_norm` und `out_head`
  - `MODEL_CLASSES["GPTModelV3"]`

- [ ] **Step 1: Write the failing tests** in a new class `GPTModelV3Test` with `TINY_V3 = {"vocab_size": 20, "context_length": 8, "emb_dim": 16, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "head_dim": 4, "ffn_dim": 24, "rope_theta": 10000.0}`

```python
def test_forward_shape(self):
    model = GPTModelV3(TINY_V3)
    self.assertEqual(model(torch.zeros(2, 8, dtype=torch.long)).shape, (2, 8, 20))

def test_parameter_count_of_main_run(self):
    cfg = {"vocab_size": 50257, "context_length": 2048, "emb_dim": 1536,
           "n_layers": 36, "n_heads": 12, "n_kv_heads": 4, "head_dim": 128,
           "ffn_dim": 4096, "rope_theta": 10000.0}
    with torch.device("meta"):
        model = GPTModelV3(cfg)
    self.assertEqual(sum(p.numel() for p in model.parameters()), 983_285_760)

def test_out_head_shares_embedding(self):
    model = GPTModelV3(TINY_V3)
    self.assertIs(model.out_head.weight, model.tok_emb.weight)

def test_is_causal(self):
    model = GPTModelV3(TINY_V3).eval()
    a = torch.randint(0, 20, (1, 8)); b = a.clone(); b[0, 5] = (a[0, 5] + 1) % 20
    torch.testing.assert_close(model(a)[:, :5], model(b)[:, :5])

def test_rope_score_depends_only_on_distance(self):
    cos, sin = rope_tables(head_dim=8, context_length=32, theta=10000.0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    def score(m, n):
        qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum()
    torch.testing.assert_close(score(2, 5), score(20, 23))

def test_rope_rotates_by_expected_angle(self):
    # Der Abstandstest gilt auch ganz ohne Drehung, deshalb hier der Winkel selbst
    cos, sin = rope_tables(head_dim=2, context_length=8, theta=10000.0)
    x = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)
    rotated = apply_rope(x, cos[3:4], sin[3:4])
    torch.testing.assert_close(rotated.flatten(), torch.tensor([math.cos(3), math.sin(3)]))

def test_gqa_matches_repeated_kv(self):
    # Attention eines Blocks gegen eine Referenz: K und V per repeat_interleave
    # auf n_heads erweitert, Softmax(QK^T/sqrt(d) + Kausalmaske) V von Hand.
    ...
    torch.testing.assert_close(block_attention_output, reference)

def test_no_bias_and_no_dropout(self):
    model = GPTModelV3(TINY_V3)
    self.assertFalse([n for n, _ in model.named_parameters() if n.endswith(".bias")])
    self.assertFalse([m for m in model.modules() if isinstance(m, nn.Dropout)])

def test_output_projections_are_scaled(self):
    torch.manual_seed(0)
    model = GPTModelV3({**TINY_V3, "emb_dim": 256, "ffn_dim": 512, "n_heads": 8, "head_dim": 32, "n_kv_heads": 4, "n_layers": 8})
    block = model.trf_blocks[0]
    self.assertAlmostEqual(block.att.out_proj.weight.std().item(), 0.02 / 4, delta=0.0005)
    self.assertAlmostEqual(block.att.q_proj.weight.std().item(), 0.02, delta=0.002)
```

Für `test_gqa_matches_repeated_kv` die Attention eines Blocks direkt aufrufen. Dazu bekommt jeder Block die Tabellen als Argument: `block.att(x, cos, sin)`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_model.GPTModelV3Test -v`
Expected: FAIL with `ImportError` for `GPTModelV3`

- [ ] **Step 3: Implement it in `model.py`**

Der Aufbau ist im Entwurf, Abschnitt 1, festgelegt. Dazu diese Entscheidungen:
- **RoPE:**
  - Konvention „rotate half“ wie Llama und Qwen: `inv_freq = 1 / theta ** (arange(0, head_dim, 2) / head_dim)`, `freqs = outer(positions, inv_freq)`, `emb = cat(freqs, freqs)`.
  - Daraus kommt `cos = emb.cos()` und `sin = emb.sin()`. `apply_rope` rechnet `x * cos + rotate_half(x) * sin` mit `rotate_half(x) = cat(-x2, x1)`.
  - Die Tabellen hängen als `register_buffer(..., persistent=False)` am Modell. So stehen sie nicht im `state_dict`.
- **Attention:**
  - Projektionen: `q_proj` (emb → n_heads·head_dim), `k_proj` und `v_proj` (emb → n_kv_heads·head_dim), `out_proj` (n_heads·head_dim → emb), alle ohne Bias.
  - `q_norm` und `k_norm` sind je eine `nn.RMSNorm(head_dim, eps=1e-6)` auf `(batch, heads, tokens, head_dim)`, angewendet vor RoPE.
  - Danach `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)`.
- **Feed-Forward:** `down(silu(gate(x)) * up(x))`, alle drei Linear ohne Bias.
- **Normen:** `nn.RMSNorm(emb_dim, eps=1e-6)` als `norm1`, `norm2` und `final_norm`.
- **Ausgabe:** `out_head.weight = tok_emb.weight`.
- **Initialisierung:** Linear und Embedding mit Standardabweichung 0,02. `att.out_proj.weight` und `ff.down.weight` mit `0.02 / sqrt(2 * n_layers)`.
- **Prüfungen:** Ist `n_heads % n_kv_heads != 0`, kommt `ValueError`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_model -v`
Expected: alle PASS, auch die alten Tests in der Datei

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/model.py tests/test_model.py
git commit -m "feat: GPTModelV3 mit Qwen3-Block"
```

---

### Task 2: Config je Modellklasse und Checkpoint-Ordner aus der Umgebung

**Files:**
- Modify: `src/infm_sota2/config.py`, `src/infm_sota2/env.py`, `tests/helpers.py`
- Test: `tests/test_config.py`, `tests/test_env.py`

**Interfaces:**
- Consumes: `V3_CONFIG_TYPES` und `MODEL_CLASSES` aus Task 1
- Produces:
  - `load_config` prüft `[model]` je nach `model_class`
  - `Environment.checkpoint_dir: Path` ist jetzt ein Feld statt einer Property. `Environment.detect` setzt es aus `SOTA2_CHECKPOINT_DIR`, leer oder nicht gesetzt heißt `base_dir / "checkpoints"`.
  - `local_env(base)` in `tests/helpers.py` setzt `checkpoint_dir=base / "checkpoints"`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
def test_v3_model_needs_v3_keys(self):
    # Hilfsfunktion schreibt smoke-cpu.toml mit model_class "GPTModelV3" und
    # den Schlüsseln von TINY_V3 aus Task 1 in eine Temp-Datei
    config = load_config(write_v3_config(self.tmp))
    self.assertEqual(config.model["n_kv_heads"], 2)

def test_v3_model_rejects_gpt2_keys(self):
    with self.assertRaisesRegex(ValueError, r"unknown setting\(s\): model.drop_rate"):
        load_config(write_v3_config(self.tmp, extra_model={"drop_rate": 0.1}))

def test_v3_model_reports_missing_key(self):
    with self.assertRaisesRegex(ValueError, r"missing setting\(s\): model.n_kv_heads"):
        load_config(write_v3_config(self.tmp, drop_model=("n_kv_heads",)))

def test_v2_model_rejects_v3_keys(self):
    # smoke-cpu.toml plus n_kv_heads
    with self.assertRaisesRegex(ValueError, r"unknown setting\(s\): model.n_kv_heads"):
        ...

# tests/test_env.py
def test_checkpoint_dir_from_environment(self):
    with patch.dict(os.environ, {"SOTA2_CHECKPOINT_DIR": "/tmp/ws/checkpoints"}):
        self.assertEqual(Environment.detect(smoke_test=True).checkpoint_dir, Path("/tmp/ws/checkpoints"))

def test_empty_checkpoint_dir_means_default(self):
    with patch.dict(os.environ, {"SOTA2_CHECKPOINT_DIR": ""}):
        self.assertEqual(Environment.detect(smoke_test=True).checkpoint_dir, Path.cwd() / "checkpoints")
```

Pretrain-Configs gibt es erst ab Task 5. Dort lernt `test_every_config_file_loads`, sie zu erkennen.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_config tests.test_env -v`
Expected: FAIL bei den neuen Tests

- [ ] **Step 3: Implement it**

- **`config.py`:**
  - `_MODEL_KEYS = {"GPTModel": _MODEL, "GPTModelV2": _MODEL, "GPTModelV3": V3_CONFIG_TYPES}`.
  - In `load_config` zuerst `_one_of("model_class", ...)` prüfen, dann `_table(top["model"], "model.", _MODEL_KEYS[top["model_class"]])`.
- **`env.py`:**
  - Neues Feld `checkpoint_dir`, gesetzt in `detect` wie `data_dir`.
  - Die Property entfällt, der Docstring nennt die neue Variable.

- [ ] **Step 4: Run all tests and check that they pass**

Run: `uv run python -m unittest discover -s tests -p 'test*.py'`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/config.py src/infm_sota2/env.py tests/helpers.py tests/test_config.py tests/test_env.py
git commit -m "feat: Modell-Schlüssel je Klasse und SOTA2_CHECKPOINT_DIR"
```

---

### Task 3: `prepare-tokens`

**Files:**
- Create: `src/infm_sota2/tokens.py`, `slurm/prepare-tokens.sbatch`
- Modify: `src/infm_sota2/__main__.py`
- Test: `tests/test_tokens.py`, `tests/test_scripts.py`

**Interfaces:**
- Produces:
  - `EOT = 50256`
  - `tokenize_parquet(source: Path, target: Path) -> int`: schreibt die Datei und gibt die Zahl der Tokens zurück
  - `prepare_tokens(train: list[Path], val: Path, out: Path, workers: int) -> None`: schreibt `<Name ohne .parquet>.bin` je Trainingsdatei und `val.bin`
  - `main(argv: list[str] | None) -> None` mit den Optionen `--train <Glob> [<Glob> …]`, `--val <Datei>`, `--out <Ordner>` und `--workers <Zahl>`. Jedes Muster muss mindestens eine Datei treffen. Ohne `--workers` gilt `len(os.sched_getaffinity(0))`.
  - Der Befehl `prepare-tokens` in `COMMANDS`

- [ ] **Step 1: Write the failing tests**

```python
def test_roundtrip_with_eot_between_documents(self):
    write_parquet(self.src / "a.parquet", ["Hello world", "Second doc"])
    tokenize_parquet(self.src / "a.parquet", self.out / "a.bin")
    tokens = array("H"); tokens.frombytes((self.out / "a.bin").read_bytes())
    self.assertEqual(GPT2.decode(list(tokens)), "Hello world<|endoftext|>Second doc<|endoftext|>")

def test_empty_and_none_text(self):
    write_parquet(self.src / "a.parquet", ["", None, "x"])
    count = tokenize_parquet(self.src / "a.parquet", self.out / "a.bin")
    self.assertEqual(count, 3)  # EOT, x, EOT

def test_second_call_skips_finished_files(self):
    prepare_tokens([self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1)
    before = (self.out / "a.bin").stat().st_mtime_ns
    prepare_tokens([self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1)
    self.assertEqual((self.out / "a.bin").stat().st_mtime_ns, before)
    self.assertTrue((self.out / "val.bin").exists())

def test_leftover_tmp_is_replaced(self):
    (self.out / "a.bin.tmp").write_bytes(b"junk")
    prepare_tokens([self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1)
    self.assertFalse((self.out / "a.bin.tmp").exists())

def test_val_file_must_not_be_in_train(self):
    with self.assertRaisesRegex(ValueError, "val"):
        prepare_tokens([self.src / "a.parquet"], self.src / "a.parquet", self.out, workers=1)

def test_glob_without_match_fails(self):
    with self.assertRaises(SystemExit):
        main(["--train", str(self.src / "nichts*.parquet"), "--val", str(self.src / "v.parquet"), "--out", str(self.out)])
```

In `tests/test_scripts.py` kommt der Test `test_prepare_tokens_job_refuses_foreign_directory` dazu, gebaut wie die anderen Tests in `JobScriptTest`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_tokens -v`
Expected: FAIL with `ModuleNotFoundError: infm_sota2.tokens`

- [ ] **Step 3: Implement it**

- **Lesen und Schreiben:**
  - Gelesen wird mit `pq.ParquetFile(source).iter_batches(columns=["text"])`.
  - Tokenisiert wird mit `tiktoken.get_encoding("gpt2").encode_ordinary_batch`, nach jedem Dokument kommt `EOT`.
  - Geschrieben wird stückweise mit `array("H", tokens).tofile(file)` in `target.name + ".tmp"`, am Ende kommt `os.replace`.
- **Ausführen:** Parallel mit `ProcessPoolExecutor(max_workers=workers)`, eine Datei pro Aufgabe. Fertige Zieldateien werden übersprungen.
- **Ausgabe:** Pro Datei eine Zeile mit dem Namen und der Zahl der Tokens.
- **Job-Skript `slurm/prepare-tokens.sbatch`:**
  - Kopf: `--job-name=sota2-prepare`, `--partition=cpu`, `--nodes=1`, `--ntasks-per-node=1`, `--cpus-per-task=96`, `--time=06:00:00`, `--output=logs/%x-%j.out`.
  - Wie die anderen Jobs prüft es, ob es im Klon läuft, und lädt `common.sh`. Dann ruft es `python -m infm_sota2 prepare-tokens "$@"` auf, ohne `srun`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_tokens tests.test_scripts tests.test_main -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/tokens.py src/infm_sota2/__main__.py slurm/prepare-tokens.sbatch tests/test_tokens.py tests/test_scripts.py
git commit -m "feat: prepare-tokens schreibt Parquet als uint16-Tokens"
```

---

### Task 4: Fenster aus den Token-Dateien lesen

**Files:**
- Modify: `src/infm_sota2/tokens.py`
- Test: `tests/test_tokens.py`

**Interfaces:**
- Consumes: Token-Dateien aus Task 3
- Produces:
  - `class TokenWindows` mit:
    - `__init__(self, files: list[Path], seq_len: int)`
    - `__len__(self) -> int`
    - `batch(self, indices: Tensor) -> tuple[Tensor, Tensor]`, gibt Eingaben und Ziele zurück, je `(n, seq_len)` als `int64`
  - `window_order(n: int, seed: int) -> Tensor`: `torch.randperm` mit eigenem `torch.Generator`
  - `local_indices(order: Tensor, seen: int, batch_size: int, rank: int, world_size: int) -> Tensor`: der zusammenhängende Teil `order[seen + rank·local : seen + (rank+1)·local]` mit `local = batch_size // world_size`

- [ ] **Step 1: Write the failing tests**

```python
def test_windows_stay_inside_one_file(self):
    write_bin(self.out / "a.bin", range(0, 11)); write_bin(self.out / "b.bin", range(100, 107))
    windows = TokenWindows([self.out / "a.bin", self.out / "b.bin"], seq_len=4)
    self.assertEqual(len(windows), 2 + 1)  # (11-1)//4 + (7-1)//4
    x, y = windows.batch(torch.tensor([2]))
    self.assertEqual(x.tolist(), [[100, 101, 102, 103]]); self.assertEqual(y.tolist(), [[101, 102, 103, 104]])

def test_two_processes_see_the_same_windows_as_one(self):
    order = window_order(64, seed=7)
    one = local_indices(order, seen=16, batch_size=8, rank=0, world_size=1)
    two = torch.cat([local_indices(order, 16, 8, r, 2) for r in (0, 1)])
    self.assertEqual(one.tolist(), two.tolist())

def test_order_depends_only_on_seed(self):
    self.assertEqual(window_order(50, 3).tolist(), window_order(50, 3).tolist())
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_tokens -v`
Expected: FAIL with `ImportError` für `TokenWindows`

- [ ] **Step 3: Implement it**

- **Memory-Map:**
  - Jede Datei wird mit `mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)` geöffnet und mit `torch.frombuffer(..., dtype=torch.uint16)` gelesen.
  - Die Warnung über den nicht beschreibbaren Puffer wird gezielt unterdrückt.
- **Fenster:**
  - Fenster `i` einer Datei sind die Tokens `[i·seq_len, i·seq_len + seq_len + 1)`.
  - Der globale Index geht über die kumulierten Fensterzahlen mit `bisect`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_tokens -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/tokens.py tests/test_tokens.py
git commit -m "feat: Trainingsfenster per Memory-Map aus den Token-Dateien"
```

---

### Task 5: Pretrain-Config, Lernrate und Budget

**Files:**
- Create: `src/infm_sota2/pretrain.py`, `configs/hauptlauf.toml`, `configs/smoke-pretrain.toml`
- Test: `tests/test_pretrain.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `_table` und `_typed` aus `config.py`, `V3_CONFIG_TYPES` aus Task 1, `TrainPrecision` aus `loop.py`
- Produces:
  - `PretrainSettings` (frozen dataclass): die Schlüssel von `[train]` aus dem Entwurf, Abschnitt 3, also `tokens`, `batch_size`, `micro_batch_size`, `learning_rate`, `min_lr_ratio`, `warmup_steps`, `decay_fraction`, `weight_decay`, `beta2`, `grad_clip`, `precision`, `compile_backend`, `fused_adamw`, `log_every`, `eval_every`, `eval_tokens` und `checkpoint_minutes`
  - `PretrainConfig` (frozen dataclass): `name`, `group`, `seed`, `model_class`, `tokens_dir: str`, `seq_len: int`, `model: dict[str, int | float]`, `train: PretrainSettings`, `raw: dict[str, Any]`
  - `load_pretrain_config(path: Path) -> PretrainConfig`: `model_class` muss `"GPTModelV3"` sein, `seq_len <= context_length`, `compile_backend = "none"` wird zu `None`
  - `total_steps(tokens: int, batch_size: int, seq_len: int) -> int` = `tokens // (batch_size · seq_len)`
  - `decay_start(total: int, decay_fraction: float, step: int, saved: int | None) -> int`
  - `learning_rate(step: int, peak: float, min_ratio: float, warmup: int, start: int, total: int) -> float`

- [ ] **Step 1: Write the failing tests**

```python
def test_main_run_config_loads(self):
    config = load_pretrain_config(CONFIGS / "hauptlauf.toml")
    self.assertEqual(total_steps(config.train.tokens, config.train.batch_size, config.seq_len), 38_146)

def test_rejects_other_model_class(self): ...  # "GPTModelV2" -> ValueError mit "model_class"

def test_lr_corner_points(self):
    lr = partial(learning_rate, peak=3e-4, min_ratio=0.1, warmup=100, start=800, total=1000)
    self.assertAlmostEqual(lr(0), 3e-6)
    self.assertAlmostEqual(lr(99), 3e-4)
    self.assertAlmostEqual(lr(800), 3e-4)
    self.assertAlmostEqual(lr(900), 3e-4 * 0.55)
    self.assertAlmostEqual(lr(1000), 3e-5)

def test_lr_takes_the_lower_of_warmup_and_decay(self):
    # Budget kleiner als der Warmup: Warmup-Faktor 0,56, Abfall-Faktor 0,325
    self.assertAlmostEqual(learning_rate(55, 3e-4, 0.1, 100, start=40, total=60), 3e-4 * 0.325)

def test_decay_start_regular(self):
    self.assertEqual(decay_start(1000, 0.2, step=10, saved=None), 800)

def test_smaller_budget_starts_decay_now(self):
    self.assertEqual(decay_start(1000, 0.2, step=900, saved=800 + 500), 900)  # gespeicherter Beginn lag noch vor uns

def test_started_decay_stays_fixed(self):
    self.assertEqual(decay_start(950, 0.2, step=900, saved=800), 800)  # kleineres Budget nach Beginn
```

`decay_start` hält sich an diese Regel: Ist `saved` gesetzt und `saved <= step`, hat der Abfall schon begonnen, und `saved` gilt. Sonst gilt `max(round(total · (1 - decay_fraction)), step)`. Ein höheres Budget nach Beginn des Abfalls lehnt erst `main` in Task 7 ab.

Dazu kommt `test_every_config_file_loads` in `tests/test_config.py`. Er lädt Dateien mit `tokens` in `[train]` jetzt mit `load_pretrain_config`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_pretrain tests.test_config -v`
Expected: FAIL with `ModuleNotFoundError: infm_sota2.pretrain`

- [ ] **Step 3: Implement it and write both configs**

- **`learning_rate`:** `peak · min(warmup_factor, decay_factor)`.
  - `warmup_factor = min(1, (step + 1) / warmup)`.
  - `decay_factor = 1` vor `start`, danach `1 - (1 - min_ratio) · min(1, (step - start) / max(1, total - start))`.
- **`configs/hauptlauf.toml`:** genau wie im Entwurf, Abschnitt 3, mit `log_every = 10`.
- **`configs/smoke-pretrain.toml`:**
  - Dasselbe Modell, verkleinert: 4 Layer, Breite 256, 4 Q- und 2 KV-Köpfe mit Breite 64, SwiGLU mit 683.
  - Daten: `seq_len = 512`, `tokens = 2_000_000_000` als Obergrenze, `batch_size = 32`, `micro_batch_size = 8`, `checkpoint_minutes = 2`, `eval_every = 100`, `eval_tokens = 200_000`.
  - Das Budget reicht weit über einen 15-Minuten-Job hinaus. Der Smoke-Test der Kette endet mit `STOP`, nicht mit `DONE`, wie in der Anleitung, Abschnitt 2.4.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_pretrain tests.test_config -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/pretrain.py configs/hauptlauf.toml configs/smoke-pretrain.toml tests/test_pretrain.py tests/test_config.py
git commit -m "feat: Pretrain-Config und WSD-Lernrate"
```

---

### Task 6: Trainingsschleife

**Files:**
- Modify: `src/infm_sota2/pretrain.py`
- Test: `tests/test_pretrain.py`

**Interfaces:**
- Consumes:
  - `TokenWindows`, `window_order` und `local_indices` aus Task 4
  - `batch_loss` aus `loop.py`
  - `Environment` aus `env.py`
- Produces:
  - `class RunState` (dataclass): `step: int`, `windows_seen: int`, `tokens: int`, `decay_start: int`, `wandb_run_id: str`
  - `make_optimizer(model: nn.Module, s: PretrainSettings) -> torch.optim.AdamW`: zwei Gruppen, Weight Decay nur auf Parametern mit `dim >= 2`, `betas=(0.9, s.beta2)`, `fused=s.fused_adamw or None`
  - `train_steps(model, eval_model, optimizer, windows, val, config, state, env, log, should_stop) -> str` gibt `"done"`, `"deadline"` oder `"stop"` zurück
    - `log: Callable[[dict[str, float], int], None]`
    - `should_stop: Callable[[int], tuple[bool, bool, str | None]]` bekommt den Schritt und gibt `(sichern, aufhören, Grund)` zurück. Aufgerufen wird es vor jedem Schritt, auch vor dem ersten, und auf Rang 0 entschieden.
  - `evaluate_tokens(eval_model, val: TokenWindows, n_windows: int, env, precision) -> float`: jeder Rang nimmt die Fenster `rank::world_size` aus den ersten `n_windows`, danach `all_reduce` der Summen

- [ ] **Step 1: Write the failing tests**

```python
def test_accumulation_matches_one_big_micro_batch(self):
    # micro_batch_size 2 und 8 bei batch_size 8: gleicher Loss und gleiche Gradientennorm
    # vor dem Clipping. Gleiche Gewichte reichen nicht: AdamW gleicht einen konstanten
    # Faktor aus, ein fehlendes / accum fiele dort nicht auf.
    a = run_steps(self.tmp, micro_batch_size=2, steps=3, log_every=1, return_log=True)
    b = run_steps(self.tmp, micro_batch_size=8, steps=3, log_every=1, return_log=True)
    for step in (1, 2, 3):
        for key in ("train/loss", "train/grad_norm"):
            self.assertAlmostEqual(a[step][key], b[step][key], places=5)

def test_batch_size_must_split_evenly(self):
    with self.assertRaisesRegex(ValueError, r"batch_size 8 .* micro_batch_size 3 .* 1 GPU"):
        run_steps(self.tmp, micro_batch_size=3, steps=1)

def test_nan_loss_raises(self):
    with self.assertRaisesRegex(FloatingPointError, "Loss is nan"):
        run_steps(self.tmp, steps=2, poison_weights=True)

def test_logs_lr_grad_norm_and_val(self):
    metrics = run_steps(self.tmp, steps=4, log_every=2, eval_every=4, return_log=True)
    self.assertEqual(sorted(metrics[2]), ["throughput/tokens_per_second", "tokens_seen", "train/grad_norm", "train/loss", "train/lr"])
    self.assertIn("val/loss", metrics[4])

def test_returns_done_at_budget(self):
    self.assertEqual(run_steps(self.tmp, steps=None, budget_steps=3, return_reason=True), "done")
```

`run_steps` ist eine Testhilfe in `tests/test_pretrain.py`. Sie schreibt kleine `.bin`-Dateien und baut ein winziges `GPTModelV3` mit fp32, ohne Compile. Dann ruft sie `train_steps` auf, mit einem `should_stop`, das nach `steps` Schritten `"stop"` meldet.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_pretrain -v`
Expected: FAIL bei den neuen Tests

- [ ] **Step 3: Implement `train_steps`**

- **Accumulation:**
  - `accum = batch_size // (micro_batch_size · world_size)`, die Teilbarkeit wird vorher geprüft.
  - Mit DDP gilt `ddp.require_backward_grad_sync = (micro == accum - 1)` wie bei nanoGPT. Das läuft auch mit `torch.compile`.
  - Jeder Loss wird durch `accum` geteilt.
- **Pro Schritt:**
  1. Lernrate in jede Parametergruppe setzen.
  2. Micro-Batches mit Autocast wie in `loop.train`.
  3. `clip_grad_norm_` gibt `train/grad_norm`, dann `optimizer.step()`.
  4. `windows_seen += batch_size`.
  5. NaN-Prüfung auf dem summierten Loss, einmal `.item()` pro Schritt, Meldung `f"Loss is {value} at step {step}"`.
- **Logging:**
  - Alle `log_every` Schritte die Metriken aus dem Entwurf, Abschnitt 3.
  - Alle `eval_every` Schritte und am Budget `val/loss` und die deutsche Log-Zeile mit Restzeit, geschrieben von Rang 0.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_pretrain -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/pretrain.py tests/test_pretrain.py
git commit -m "feat: schrittbasierte Pretrain-Schleife mit Accumulation"
```

---

### Task 7: Checkpoint, Fortsetzen, Frist, STOP und der Befehl `pretrain`

**Files:**
- Modify: `src/infm_sota2/pretrain.py`, `src/infm_sota2/__main__.py`
- Test: `tests/test_pretrain.py`, `tests/test_ddp.py`

**Interfaces:**
- Consumes: alles aus Task 5 und Task 6, dazu `git_commit` aus `results.py`
- Produces:
  - `run_dir(env: Environment, config: PretrainConfig) -> Path` = `env.checkpoint_dir / config.name`
  - `save_state(path: Path, model: nn.Module, optimizer, state: RunState, config: PretrainConfig) -> None`
    - schreibt `{"model_state_dict", "optimizer_state_dict", "metadata": {...}}`, erst nach `last.pt.tmp`, dann `os.replace`
    - `metadata` enthält die Felder von `RunState`, `config` (`raw`), `git_commit` und `name`
    - `loop.load_checkpoint` lädt die Datei damit unverändert
  - `RESUME_ALLOWED = {"train.micro_batch_size", "train.compile_backend", "train.eval_every", "train.log_every", "train.checkpoint_minutes", "train.tokens"}`
  - `config_differences(saved: dict, new: dict) -> list[str]`: Punkt-Namen der abweichenden Schlüssel ohne `RESUME_ALLOWED`
  - `main(argv)` mit den Optionen:
    - `--config`
    - `--resume auto`
    - `--micro-batch-size N`
    - `--tokens N`: `int()`, also auch mit `_`
    - `--stop-at <Unix-Sekunden>`
    - `--print-run-dir`: gibt den Lauf-Ordner aus und endet
  - Der Befehl `pretrain` in `COMMANDS`

- [ ] **Step 1: Write the failing tests**

```python
def test_resume_is_exact(self):
    straight = run_main(self.tmp / "a", ["--tokens", str(6 * TOKENS_PER_STEP)])
    run_main(self.tmp / "b", ["--tokens", str(6 * TOKENS_PER_STEP)], stop_after=3)
    resumed = run_main(self.tmp / "b", ["--resume", "auto"])
    for key in straight: torch.testing.assert_close(straight[key], resumed[key], rtol=0, atol=0)

def test_stop_file_saves_and_exits_zero(self):
    touch(run_dir / "STOP") nach Schritt 2 -> main endet ohne Fehler, last.pt hat step 2, Log "Angehalten (STOP)", kein DONE

def test_deadline_saves_and_exits_zero(self):
    # infm_sota2.pretrain.time.time per unittest.mock.patch: erst vor, dann nach --stop-at
    -> nach 2 Schritten "Pausiert (Frist)", last.pt hat step 2, Exit ohne Fehler

def test_deadline_before_first_step_exits_one(self):
    with self.assertRaises(SystemExit) as raised: main([..., "--stop-at", str(int(time.time()) - 60)])
    self.assertEqual(raised.exception.code, 1)

def test_stop_before_first_step_exits_zero(self):
    STOP vor dem Start anlegen -> kein Schritt, main endet ohne Fehler, Log "Angehalten (STOP)", kein DONE

def test_budget_reached_at_start_writes_done(self):
    last.pt nach 3 Schritten, Fortsetzen mit --tokens 3 * TOKENS_PER_STEP -> kein Schritt, DONE, Log "Fertig (Budget erreicht)", Exit ohne Fehler

def test_done_file_at_budget(self): DONE existiert, Log "Fertig (Budget erreicht)"
def test_start_with_done_does_nothing(self): vorhandenes DONE -> main kehrt sofort zurück, last.pt unverändert

def test_changed_config_is_refused(self):
    # last.pt mit learning_rate 1e-3, neue Config 2e-3
    with self.assertRaisesRegex(ValueError, "train.learning_rate"): ...

def test_resume_without_tokens_keeps_saved_budget(self): ...
def test_smaller_tokens_start_decay_now(self): metadata.decay_start == step beim Fortsetzen
def test_higher_tokens_after_decay_started_is_refused(self):
    # last.pt mit decay_start <= step, Fortsetzen mit --tokens über dem gespeicherten Budget
    with self.assertRaisesRegex(ValueError, "decay"): ...; last.pt unverändert (mtime)
def test_tokens_below_seen_is_refused(self):  # Review Focus 1
    with self.assertRaisesRegex(ValueError, "already seen"): ...; last.pt unverändert (mtime)
def test_fresh_start_refuses_existing_last_pt(self):  # Review Focus 2
    with self.assertRaisesRegex(ValueError, "--resume auto"): ...
def test_leftover_tmp_does_not_break_resume(self):  # Review Focus 5
    (run_dir / "last.pt.tmp").write_bytes(b"junk") -> Fortsetzen klappt
def test_budget_beyond_data_is_refused(self): --tokens größer als Fenster · seq_len -> ValueError vor dem Start
def test_last_pt_loads_with_load_checkpoint(self): loop.load_checkpoint(last.pt, GPTModelV3(...)) gibt metadata mit "step"
def test_print_run_dir(self): Ausgabe == env.checkpoint_dir / name
```

In `tests/test_ddp.py` kommt ein `@slow`-Test dazu: Zwei Gloo-Prozesse trainieren 4 Schritte und ergeben dieselben Gewichte wie ein Prozess, bis auf Rundung.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_pretrain -v`
Expected: FAIL bei den neuen Tests

- [ ] **Step 3: Implement `main`**

Ablauf:
1. Config laden. Mit `--print-run-dir` den Lauf-Ordner ausgeben und enden.
2. `init_distributed` aufrufen.
3. `DONE` da: enden.
4. `last.pt` da ohne `--resume auto`: Fehler.
5. Zustand laden oder neu anlegen:
   - neu: `tokens` aus der Config oder `--tokens`, eine neue `wandb.util.generate_id()`
   - fortgesetzt: zuerst `config_differences` prüfen, dann den Zustand übernehmen. `--tokens` ersetzt das Budget. Ist es kleiner als die gesehenen Tokens, kommt ein Fehler. Hat der Abfall schon begonnen (`decay_start <= step`, wie in Task 5) und ist es größer als das gespeicherte Budget, kommt ebenfalls ein Fehler.
6. Daten und Budget prüfen.
7. Den Abfall neu berechnen.
8. Modell bauen: Gewichte laden, dann DDP, dann `torch.compile`, dann den Optimizer bauen und seinen Zustand laden.
9. W&B auf Rang 0 starten mit `id=state.wandb_run_id, resume="allow"`.
10. Die Startzeile ausgeben.
11. `train_steps` laufen lassen. `should_stop` prüft auf Rang 0 vor jedem Schritt `--stop-at`, die Datei `STOP` und den Abstand zur letzten Sicherung. Mit DDP schickt es das Ergebnis per `dist.broadcast` eines Tensors an alle Ränge.
12. Je nach Grund sichern, bei `"done"` die Datei `DONE` schreiben und die Endzeile ausgeben.
13. Kam die Frist vor dem ersten Schritt, endet `main` mit `SystemExit(1)`. Ohne Schritt, aber ohne Fehler enden zwei Fälle: Ist das Budget beim Start schon erreicht, gibt `train_steps` sofort `"done"` zurück, `DONE` entsteht. Liegt `STOP` vor dem ersten Schritt da, kommt `Angehalten (STOP)`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_pretrain tests.test_main -v` und `SOTA2_SLOW_TESTS=1 uv run python -m unittest tests.test_ddp -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/infm_sota2/pretrain.py src/infm_sota2/__main__.py tests/test_pretrain.py tests/test_ddp.py
git commit -m "feat: pretrain mit Checkpoint, Fortsetzen, Frist und STOP"
```

---

### Task 8: Slurm-Kette `slurm/pretrain.sbatch`

**Files:**
- Create: `slurm/pretrain.sbatch`
- Test: `tests/test_scripts.py`

**Interfaces:**
- Consumes: `pretrain --print-run-dir`, `--resume auto` und `--stop-at` aus Task 7
- Produces: das Jobskript aus dem Entwurf, Abschnitt 5

- [ ] **Step 1: Write the failing tests** in a new class `PretrainChainTest`

Das Setup baut einen Klon nach: `pyproject.toml`, `slurm/pretrain.sbatch` und `slurm/common.sh` kopiert, eine leere `.venv/bin/activate`. Dazu kommen nachgebaute Befehle im `PATH`:
- `python` gibt bei `--print-run-dir` `$RUN_DIR` aus.
- `srun` protokolliert seine Argumente, legt je nach `FAKE_SRUN` die Datei `DONE` an und endet mit `FAKE_RC`.
- `sbatch` protokolliert seine Argumente und `SOTA2_CHAIN_JOB`.
- `squeue` gibt bei `-o %e` `2026-12-20T12:00:00` und bei `-o %l` `3-00:00:00` aus.
- `scontrol` gibt `node01` aus.

```python
def test_pause_submits_successor_with_same_resources(self):
    result = self.run_job(["--config", "configs/hauptlauf.toml"])
    call = self.sbatch_calls()[0]
    for part in ["--dependency=afterany:42", "--partition=gpu_h100", "--nodes=2", "--gres=gpu:4", "--cpus-per-task=96", "--time=3-00:00:00", "--config configs/hauptlauf.toml"]:
        self.assertIn(part, call)
    self.assertIn("SOTA2_CHAIN_JOB=2", call)

def test_done_submits_nothing(self): FAKE_SRUN=done -> keine sbatch-Zeile, Exit 0
def test_stop_file_at_start_runs_nothing(self): STOP im RUN_DIR -> weder srun noch sbatch, "Angehalten (STOP)" im stdout, Exit 0
def test_done_file_at_start_runs_nothing(self): DONE im RUN_DIR -> weder srun noch sbatch, "Fertig (Budget erreicht)" im stdout, Exit 0
def test_failure_submits_nothing(self): FAKE_RC=1 -> keine sbatch-Zeile, Exit != 0
def test_fifth_job_submits_nothing(self): SOTA2_CHAIN_JOB=5 -> keine sbatch-Zeile, Meldung im stdout
def test_stop_at_default_and_override(self):
    # 2026-12-20T12:00:00 minus 20 Minuten, mit SOTA2_STOP_MINUTES=5 minus 5 Minuten
    self.assertIn(f"--stop-at {epoch('2026-12-20T11:40:00')}", self.srun_calls()[0])
def test_srun_resumes_automatically(self): "--resume auto" in der srun-Zeile
def test_mail_user_passed_on_when_set(self): mit SOTA2_MAIL gesetzt -> "--mail-user=" in der sbatch-Zeile, ohne -> nicht
def test_pretrain_job_refuses_foreign_directory(self): wie die anderen JobScriptTest-Tests
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_scripts.PretrainChainTest -v`
Expected: FAIL, weil `slurm/pretrain.sbatch` fehlt

- [ ] **Step 3: Write `slurm/pretrain.sbatch`**

- **Kopf:** wie im Entwurf, Abschnitt 5.
- **Lauf:**
  - Im Klon prüfen, `cd "$SLURM_SUBMIT_DIR"`, `source slurm/common.sh`.
  - `run_dir=$(python -m infm_sota2 pretrain --print-run-dir "$@")`.
  - `DONE` da: `Fertig (Budget erreicht)` ausgeben, `exit 0`. `STOP` da: `Angehalten (STOP)` ausgeben, `exit 0`.
  - Ende und Zeitlimit holen: `end=$(squeue -h -j "$SLURM_JOB_ID" -o %e)` und `limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l)`.
  - `stop_at=$(( $(date -d "$end" +%s) - ${SOTA2_STOP_MINUTES:-20} * 60 ))`.
  - Starten mit `srun --kill-on-bad-exit=1 torchrun ...`, die Optionen wie in `train_instruct.sbatch`, dann `-m infm_sota2 pretrain --resume auto --stop-at "$stop_at" "$@" || rc=$?`.
- **Danach:**
  - `rc != 0`: `exit "$rc"`.
  - `DONE` oder `STOP` da: `exit 0`.
  - Ist `${SOTA2_CHAIN_JOB:-1}` mindestens 5: Meldung und `exit 0`.
  - Sonst `SOTA2_CHAIN_JOB=$((n + 1)) sbatch --dependency=afterany:"$SLURM_JOB_ID" --partition="$SLURM_JOB_PARTITION" --nodes="$SLURM_NNODES" --gres=gpu:"$SLURM_GPUS_ON_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" --time="$limit"`. Dazu kommt `--mem="${SLURM_MEM_PER_NODE}M"`, wenn die Variable gesetzt ist, und `--mail-user="$SOTA2_MAIL"`, wenn nicht leer. Danach `"$SLURM_SUBMIT_DIR/slurm/pretrain.sbatch" "$@"`.
- **Kommentar oben:** wie abschicken, mit dem Befehl aus der Anleitung, ohne `@`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest tests.test_scripts -v`
Expected: alle PASS, auch Syntax, `--kill-on-bad-exit=1` und keine persönlichen Daten

- [ ] **Step 5: Commit**

```bash
git add slurm/pretrain.sbatch tests/test_scripts.py
git commit -m "feat: Slurm-Kette für den Hauptlauf"
```

---

### Task 9: Instruct-Tuning ab eigenem Checkpoint

**Files:**
- Modify: `scripts/train_instruct.py`, `src/infm_sota2/loop.py`, `src/infm_sota2/instruct.py`
- Create: `configs/instruct-hauptlauf.toml`
- Test: `tests/test_loop.py`, `tests/test_instruct.py`

**Interfaces:**
- Consumes: `last.pt` aus Task 7, `run(..., init_checkpoint=...)` aus `train.py`
- Produces:
  - `scripts/train_instruct.py --init <Datei>`: Im Modus `--check` muss die Datei existieren, sonst gibt das Skript sie als `init_checkpoint` an `run` weiter.
  - `MINI_SMOLTALK_RATIOS = (0.8, 0.1)` in `instruct.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_loop.py: W1
def test_final_validation_after_log_step(self):
    # 10 Schritte pro Epoche, eval_every 4, log_every 5: Schritt 10 ist ein Log-Schritt
    result = train(..., epochs=1, eval_every=4, log_every=5, ...)
    self.assertEqual(result.val_losses[-1][0], 10)

# tests/test_instruct.py: W2 und --init
def test_mini_without_ratios_uses_mini_ratios(self):
    # main(["--config", "configs/smoke-cpu.toml", "--mini", "--seq-len", "32", "--check"]) endet ohne parser.error
def test_check_reports_missing_init(self):
    with self.assertRaises(FileNotFoundError): main([... "--check", "--init", str(self.tmp / "fehlt.pt")])
def test_init_loads_pretrain_checkpoint(self):
    # save_state eines winzigen GPTModelV3, dann run(...) mit init_checkpoint: die Gewichte vor dem Training sind die gespeicherten
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `uv run python -m unittest tests.test_loop tests.test_instruct -v`
Expected: FAIL bei den neuen Tests

- [ ] **Step 3: Implement it**

- **W1 in `loop.train`:**
  - Am Ende jeder Epoche validieren, wenn der letzte Schritt kein Prüfschritt war, also `step % eval_every != 0`.
  - `check_validation` loggt `train/loss` nur, wenn `running_steps > 0`.
- **W2:** Mit `--mini` gelten die Werte aus `MINI_SMOLTALK_RATIOS`, wenn weder die Config noch die Optionen Werte haben.
- **`configs/instruct-hauptlauf.toml`:**
  - `model_class = "GPTModelV3"`, `[model]` wie `hauptlauf.toml`.
  - `instruct_files = "smol-smoltalk/data"`, `seq_len = 2048`, `train_ratio = 0.9`, `val_ratio = 0.005`.
  - `batch_size = 32`, `learning_rate = 2e-5`, `epochs = 1`, `weight_decay = 0.1`, `grad_clip = 1.0`, `eval_every = 1000`, `log_every = 50`.
  - Jeder Prozess prüft alle Validierungsdaten in fp32. Deshalb bleiben es wenige, rund 2500 Gespräche, und `fit` gibt dem Validierungs-Loader nur den Batch pro Prozess.
  - `precision = "bf16-mixed"`, `compile_backend = "inductor"`, `fused_adamw = true`.
  - `save_checkpoint = true`, `report = true`, `evaluate_pretrained = false`.
  - `[generation]` wie in `smoltalk-small.toml`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `uv run python -m unittest discover -s tests -p 'test*.py'`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/train_instruct.py src/infm_sota2/loop.py src/infm_sota2/instruct.py configs/instruct-hauptlauf.toml tests/test_loop.py tests/test_instruct.py
git commit -m "feat: Instruct-Tuning ab Pretrain-Checkpoint, Fixes W1 und W2"
```

---

### Task 10: Doku und Durchlauf von Hand

**Files:**
- Modify: `docs/hauptlauf.md`, `docs/code.md`, `README.md`

- [ ] **Step 1: Anleitung an den Code angleichen**
  - In `docs/hauptlauf.md` den Hinweis „Entwurf: … entstehen erst mit der Umsetzung“ entfernen.
  - Jeden Befehl und jede Log-Zeile gegen den Code prüfen: `Pausiert (Frist)`, `Angehalten (STOP)`, `Fertig (Budget erreicht)`, `Fortgesetzt bei Schritt` und `Loss is nan`.
- [ ] **Step 2: Verweise setzen**
  - `docs/code.md` bekommt je einen Absatz zu `tokens.py` und `pretrain.py`.
  - Die README bekommt einen Link auf `docs/hauptlauf.md`.
- [ ] **Step 3: Mini-Lauf auf der CPU**

```bash
uv run python -m infm_sota2 mini-parquet data
uv run python -m infm_sota2 prepare-tokens --train "data/smoke-train.parquet" --val data/smoke-validation.parquet --out data/tokens/smoke --workers 2
```

Dann einen Lauf mit einer CPU-Fassung von `smoke-pretrain.toml` in einem Temp-Ordner starten: winzig, `compile_backend = "none"`, `fused_adamw = false`, `precision = "fp32"`, `tokens = "tokens/smoke"`.
1. Nach einigen Schritten `STOP` anlegen. Die Ausgabe zeigt `Angehalten (STOP)`.
2. `STOP` löschen und mit `--resume auto` weiterlaufen lassen. Die Ausgabe zeigt `Fortgesetzt bei Schritt`, am Ende `Fertig (Budget erreicht)`, und `DONE` liegt da.

- [ ] **Step 4: Alle Prüfungen**

Run: `uv run ruff check && uv run ruff format --check && uv run pyright && SOTA2_SLOW_TESTS=1 uv run python -m unittest discover -s tests -p 'test*.py'`
Expected: keine Fehler, alle Tests PASS

- [ ] **Step 5: Commit**

```bash
git add docs/hauptlauf.md docs/code.md README.md
git commit -m "docs: Anleitung und Codeübersicht für den Hauptlauf"
```
