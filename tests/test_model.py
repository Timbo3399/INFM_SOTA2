import hashlib
import math
import tempfile
from pathlib import Path
from unittest import TestCase

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from infm_sota2.model import (
    GPT2_LARGE_CONFIG,
    GPT2_MEDIUM_CONFIG,
    GPT2_SMALL_CONFIG,
    FeedForward,
    GPTModel,
    GPTModelV2,
    GPTModelV3,
    MultiHeadAttention,
    TransformerBlockV3,
    apply_rope,
    build_model,
    convert_v1_state_dict,
    download_weights,
    load_pretrained,
    rope_tables,
    sha256_of,
)
from tests.helpers import TINY_CONFIG, tiny_model


class GPTModelTest(TestCase):
    def test_gpt_model_returns_logits_per_token(self):
        model = tiny_model(seed=123)

        logits = model(torch.randint(0, 20, (3, 5)))

        self.assertEqual(logits.shape, (3, 5, 20))

    def test_logits_ignore_future_tokens(self):
        model = tiny_model(seed=123).eval()
        tokens = torch.randint(0, 20, (1, 6))
        changed = tokens.clone()
        changed[0, 4:] = (changed[0, 4:] + 1) % 20

        self.assertTrue(torch.allclose(model(tokens)[:, :4], model(changed)[:, :4]))


CPU = torch.device("cpu")


class BuildModelTest(TestCase):
    def test_build_model_is_seeded(self):
        first = build_model(GPTModel, TINY_CONFIG, seed=1, device=CPU)
        second = build_model(GPTModel, TINY_CONFIG, seed=1, device=CPU)

        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)


class LoadPretrainedTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "weights.pth"
        self.original = tiny_model(seed=1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_pretrained_restores_weights(self):
        torch.save(self.original.state_dict(), self.path)

        loaded = load_pretrained(GPTModel, TINY_CONFIG, self.path, CPU)

        for key, value in self.original.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)

    def test_load_pretrained_is_strict(self):
        state = self.original.state_dict()
        del state["out_head.weight"]
        torch.save(state, self.path)

        with self.assertRaisesRegex(RuntimeError, "out_head.weight"):
            load_pretrained(GPTModel, TINY_CONFIG, self.path, CPU)

    def test_load_pretrained_uses_rng_like_plain_construction(self):
        # Wie der alte Notebook-Code: kein eigener Seed, damit das Nachtrainieren
        # danach dieselben Zufallszahlen bekommt
        torch.save(self.original.state_dict(), self.path)
        torch.manual_seed(5)
        GPTModel(TINY_CONFIG)
        expected = torch.rand(1)

        torch.manual_seed(5)
        load_pretrained(GPTModel, TINY_CONFIG, self.path, CPU)

        self.assertTrue(torch.equal(torch.rand(1), expected))


def v1_with_tanh_gelu(**overrides: int | float | bool):
    """V1 mit derselben GELU-Näherung wie V2, sonst weichen die Logits leicht ab."""
    model = tiny_model(seed=1, **overrides).eval()
    for module in model.modules():
        if isinstance(module, FeedForward):
            module.layers[1] = nn.GELU(approximate="tanh")
    return model


class GPTModelV2Test(TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tokens = torch.randint(0, 20, (2, 6))

    def converted(self, v1, **overrides: int | float | bool) -> GPTModelV2:
        v2 = GPTModelV2({**TINY_CONFIG, **overrides}).eval()
        v2.load_state_dict(convert_v1_state_dict(v1.state_dict()))
        return v2

    def test_matches_v1_with_converted_weights(self):
        v1 = v1_with_tanh_gelu()

        v2 = self.converted(v1)

        self.assertTrue(torch.allclose(v1(self.tokens), v2(self.tokens), atol=1e-5))

    def test_ignores_future_tokens(self):
        model = GPTModelV2(TINY_CONFIG).eval()
        changed = self.tokens.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 20

        self.assertTrue(
            torch.allclose(model(self.tokens)[:, :4], model(changed)[:, :4])
        )

    def test_converts_without_qkv_bias(self):
        v1 = v1_with_tanh_gelu(qkv_bias=False)

        v2 = self.converted(v1, qkv_bias=False)

        self.assertTrue(torch.allclose(v1(self.tokens), v2(self.tokens), atol=1e-5))

    def test_math_kernel_gives_same_logits(self):
        model = GPTModelV2(TINY_CONFIG).eval()

        with sdpa_kernel(SDPBackend.MATH):
            math_logits = model(self.tokens)

        self.assertTrue(torch.allclose(model(self.tokens), math_logits, atol=1e-6))

    def test_has_no_mask_buffer(self):
        keys = GPTModelV2(TINY_CONFIG).state_dict()

        self.assertEqual([key for key in keys if "mask" in key], [])

    def test_load_pretrained_converts_v1_file(self):
        v1 = v1_with_tanh_gelu()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1.pth"
            torch.save(v1.state_dict(), path)

            v2 = load_pretrained(GPTModelV2, TINY_CONFIG, path, CPU).eval()

        self.assertTrue(torch.allclose(v1(self.tokens), v2(self.tokens), atol=1e-5))

    def test_rejects_emb_dim_not_divisible_by_heads(self):
        with self.assertRaisesRegex(ValueError, "n_heads"):
            GPTModelV2({**TINY_CONFIG, "n_heads": 3})


class Gpt2SmallConfigTest(TestCase):
    def test_matches_openai_gpt2_small(self):
        self.assertEqual(
            GPT2_SMALL_CONFIG,
            {
                "vocab_size": 50257,
                "context_length": 1024,
                "emb_dim": 768,
                "n_heads": 12,
                "n_layers": 12,
                "drop_rate": 0.1,
                "qkv_bias": True,
            },
        )


class DownloadWeightsTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.source = self.dir / "source.pth"
        self.source.write_bytes(b"pretend these are weights")
        self.sha256 = hashlib.sha256(b"pretend these are weights").hexdigest()
        self.dest = self.dir / "weights" / "gpt2.pth"

    def tearDown(self):
        self.tmp.cleanup()

    def test_medium_and_large_differ_from_small_in_size_only(self):
        # GPT-2 Medium und Large aus dem GPT-2-Paper (Tabelle 2)
        sizes = {"medium": (GPT2_MEDIUM_CONFIG, 24, 1024, 16)}
        sizes["large"] = (GPT2_LARGE_CONFIG, 36, 1280, 20)
        for name, (config, n_layers, emb_dim, n_heads) in sizes.items():
            with self.subTest(model=name):
                self.assertEqual(
                    config,
                    {
                        **GPT2_SMALL_CONFIG,
                        "n_layers": n_layers,
                        "emb_dim": emb_dim,
                        "n_heads": n_heads,
                    },
                )

    def test_sha256_of_matches_hashlib(self):
        self.assertEqual(sha256_of(self.source), self.sha256)

    def test_download_copies_file_with_matching_hash(self):
        path = download_weights(self.source.as_uri(), self.sha256, self.dest)

        self.assertEqual(path, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"pretend these are weights")
        self.assertFalse(self.dest.with_name("gpt2.pth.part").exists())

    def test_download_rejects_wrong_hash_and_leaves_no_file(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            download_weights(self.source.as_uri(), "0" * 64, self.dest)

        self.assertFalse(self.dest.exists())
        self.assertFalse(self.dest.with_name("gpt2.pth.part").exists())

    def test_existing_file_is_verified_not_downloaded(self):
        self.dest.parent.mkdir()
        self.dest.write_bytes(b"pretend these are weights")
        missing = (self.dir / "does-not-exist.pth").as_uri()

        path = download_weights(missing, self.sha256, self.dest)

        self.assertEqual(path, self.dest)

    def test_existing_file_with_wrong_hash_raises(self):
        self.dest.parent.mkdir()
        self.dest.write_bytes(b"truncated")

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            download_weights(self.source.as_uri(), self.sha256, self.dest)

    def test_leftover_partial_download_is_replaced(self):
        self.dest.parent.mkdir()
        self.dest.with_name("gpt2.pth.part").write_bytes(b"half a fi")

        download_weights(self.source.as_uri(), self.sha256, self.dest)

        self.assertEqual(self.dest.read_bytes(), b"pretend these are weights")


def split_heads(x, num_heads):
    batch, num_tokens, d_out = x.shape
    return x.view(batch, num_tokens, num_heads, d_out // num_heads).transpose(1, 2)


class MultiHeadAttentionTest(TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.attention = MultiHeadAttention(
            d_in=3, d_out=4, context_length=6, dropout=0.0, num_heads=2
        )

    def test_returns_d_out_features_per_token(self):
        output = self.attention(torch.rand(2, 6, 3))

        self.assertEqual(output.shape, (2, 6, 4))

    def test_ignores_future_tokens(self):
        inputs = torch.rand(2, 6, 3)
        changed = inputs.clone()
        changed[:, 3:] = torch.rand(2, 3, 3)

        output = self.attention(inputs)
        changed_output = self.attention(changed)

        self.assertTrue(torch.allclose(output[:, :3], changed_output[:, :3]))

    def test_matches_pytorch_causal_attention(self):
        inputs = torch.rand(2, 6, 3)

        heads = F.scaled_dot_product_attention(
            split_heads(self.attention.W_query(inputs), num_heads=2),
            split_heads(self.attention.W_key(inputs), num_heads=2),
            split_heads(self.attention.W_value(inputs), num_heads=2),
            is_causal=True,
        )
        expected = self.attention.out_proj(heads.transpose(1, 2).reshape(2, 6, 4))

        self.assertTrue(torch.allclose(self.attention(inputs), expected, atol=1e-6))

    def test_rejects_d_out_not_divisible_by_num_heads(self):
        with self.assertRaisesRegex(
            AssertionError, "d_out must be divisible by num_heads"
        ):
            MultiHeadAttention(
                d_in=3, d_out=5, context_length=6, dropout=0.0, num_heads=2
            )

    def test_rejects_sequences_longer_than_context_length(self):
        with self.assertRaisesRegex(
            AssertionError, "Number of tokens 7 exceeds context length 6"
        ):
            self.attention(torch.rand(1, 7, 3))


TINY_V3 = {
    "vocab_size": 20,
    "context_length": 8,
    "emb_dim": 16,
    "n_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 4,
    "ffn_dim": 24,
    "rope_theta": 10000.0,
}


class GPTModelV3Test(TestCase):
    def test_forward_shape(self):
        model = GPTModelV3(TINY_V3)
        self.assertEqual(model(torch.zeros(2, 8, dtype=torch.long)).shape, (2, 8, 20))

    def test_parameter_count_of_main_run(self):
        cfg = {
            "vocab_size": 50257,
            "context_length": 2048,
            "emb_dim": 1536,
            "n_layers": 36,
            "n_heads": 12,
            "n_kv_heads": 4,
            "head_dim": 128,
            "ffn_dim": 4096,
            "rope_theta": 10000.0,
        }
        with torch.device("meta"):
            model = GPTModelV3(cfg)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 983_285_760)

    def test_out_head_shares_embedding(self):
        model = GPTModelV3(TINY_V3)
        self.assertIs(model.out_head.weight, model.tok_emb.weight)

    def test_is_causal(self):
        model = GPTModelV3(TINY_V3).eval()
        a = torch.randint(0, 20, (1, 8))
        b = a.clone()
        b[0, 5] = (a[0, 5] + 1) % 20
        torch.testing.assert_close(model(a)[:, :5], model(b)[:, :5])

    def test_rope_score_depends_only_on_distance(self):
        cos, sin = rope_tables(head_dim=8, context_length=32, theta=10000.0)
        q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

        def score(m, n):
            qm = apply_rope(q, cos[m : m + 1], sin[m : m + 1])
            kn = apply_rope(k, cos[n : n + 1], sin[n : n + 1])
            return (qm * kn).sum()

        torch.testing.assert_close(score(2, 5), score(20, 23))

    def test_rope_rotates_by_expected_angle(self):
        # Der Abstandstest gilt auch ganz ohne Drehung, deshalb hier der Winkel selbst
        cos, sin = rope_tables(head_dim=2, context_length=8, theta=10000.0)
        x = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)
        rotated = apply_rope(x, cos[3:4], sin[3:4])
        torch.testing.assert_close(
            rotated.flatten(), torch.tensor([math.cos(3), math.sin(3)])
        )

    def test_gqa_matches_repeated_kv(self):
        # Attention eines Blocks gegen eine Referenz: K und V per repeat_interleave
        # auf n_heads erweitert, Softmax(QK^T/sqrt(d) + Kausalmaske) V von Hand.
        block = GPTModelV3(TINY_V3).trf_blocks[0]
        assert isinstance(block, TransformerBlockV3)
        att = block.att
        x = torch.randn(2, 8, 16)
        c, s = rope_tables(4, 8, 10000.0)
        block_attention_output = att(x, c, s)

        def heads(proj):
            return proj(x).view(2, 8, -1, 4).transpose(1, 2)

        q = apply_rope(att.q_norm(heads(att.q_proj)), c, s)
        k = apply_rope(att.k_norm(heads(att.k_proj)), c, s).repeat_interleave(2, 1)
        v = heads(att.v_proj).repeat_interleave(2, 1)
        scores = q @ k.transpose(-2, -1) / 2
        scores.masked_fill_(torch.ones(8, 8, dtype=torch.bool).triu(1), -torch.inf)
        reference = att.out_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape_as(x))
        torch.testing.assert_close(block_attention_output, reference)

    def test_no_bias_and_no_dropout(self):
        model = GPTModelV3(TINY_V3)
        self.assertFalse(
            [n for n, _ in model.named_parameters() if n.endswith(".bias")]
        )
        self.assertFalse([m for m in model.modules() if isinstance(m, nn.Dropout)])

    def test_output_projections_are_scaled(self):
        torch.manual_seed(0)
        model = GPTModelV3(
            {
                **TINY_V3,
                "emb_dim": 256,
                "ffn_dim": 512,
                "n_heads": 8,
                "head_dim": 32,
                "n_kv_heads": 4,
                "n_layers": 8,
            }
        )
        block = model.trf_blocks[0]
        assert isinstance(block, TransformerBlockV3)
        self.assertAlmostEqual(
            block.att.out_proj.weight.std().item(), 0.02 / 4, delta=0.0005
        )
        self.assertAlmostEqual(block.att.q_proj.weight.std().item(), 0.02, delta=0.002)


class KVCacheTest(TestCase):
    """Mit Cache dieselben Logits wie ohne, egal in welchen Stücken."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = GPTModelV3(TINY_V3).eval()
        self.idx = torch.randint(0, 20, (2, 8))
        self.full = self.model(self.idx)

    def test_token_by_token_matches_full_forward(self):
        cache = self.model.new_cache()
        parts = [self.model(self.idx[:, :3], cache)]
        parts += [self.model(self.idx[:, i : i + 1], cache) for i in range(3, 8)]

        torch.testing.assert_close(torch.cat(parts, dim=1), self.full)
        self.assertEqual(cache.length, 8)

    def test_several_tokens_after_cached_ones(self):
        cache = self.model.new_cache()
        parts = [self.model(self.idx[:, :3], cache), self.model(self.idx[:, 3:], cache)]

        torch.testing.assert_close(torch.cat(parts, dim=1), self.full)

    def test_rejects_more_tokens_than_the_context(self):
        cache = self.model.new_cache()
        self.model(self.idx, cache)

        with self.assertRaisesRegex(ValueError, "9 tokens exceed the cache of 8"):
            self.model(self.idx[:, :1], cache)
