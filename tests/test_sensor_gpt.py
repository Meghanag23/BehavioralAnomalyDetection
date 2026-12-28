# tests/test_sensor_gpt.py  --  S7 unit tests for src/sensor_gpt.py
# Run from the repo root:  python -m pytest tests/test_sensor_gpt.py -v
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sensor_gpt import (SensorGPT, GPTConfig, make_config, lm_loss,
                        window_perplexity, count_parameters)

# Household vocabularies from the tokenizer (<PAD> and <UNK> are the last two ids)
HOUSEHOLDS = {"aruba_milan": (24, 22), "cairo": (18, 16)}      # name: (vocab_size, pad_id)


def tiny_config(vocab_size=24, pad_id=22, **kw):
    base = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)
    base.update(kw)
    return GPTConfig(vocab_size=vocab_size, pad_id=pad_id, **base)


def random_batch(cfg, B=4, T=63, seed=0):
    g = torch.Generator().manual_seed(seed)
    real = cfg.pad_id                                   # ids below pad_id are real sensor tokens
    tokens = torch.randint(0, real, (B, T), generator=g)
    hours = torch.randint(0, 24, (B, T), generator=g)
    days = torch.randint(0, 7, (B, T), generator=g)
    targets = torch.randint(0, real, (B, T), generator=g)
    return tokens, hours, days, targets


@pytest.mark.parametrize("name", HOUSEHOLDS)
def test_output_shape_matches_household_vocab(name):
    vocab_size, pad_id = HOUSEHOLDS[name]
    cfg = tiny_config(vocab_size, pad_id)
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    assert model(tokens, hours, days).shape == (4, 63, vocab_size)


def test_accepts_full_64_token_window():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg, T=64)
    assert model(tokens, hours, days).shape == (4, 64, 24)


def test_plan_preset_is_about_12M_parameters():
    n = count_parameters(SensorGPT(make_config(24, 22, "plan")))
    print(f"plan preset: {n:,} parameters")
    assert 11_500_000 <= n <= 12_500_000


def test_poc_preset_matches_proof_of_concept_size():
    n = count_parameters(SensorGPT(make_config(24, 22, "poc")))
    print(f"poc preset: {n:,} parameters")
    assert 600_000 <= n <= 1_000_000


def test_parameter_count_depends_little_on_vocab():
    a = count_parameters(SensorGPT(make_config(24, 22, "plan")))
    b = count_parameters(SensorGPT(make_config(18, 16, "plan")))
    assert 0 < a - b < 10_000          # only the 6 extra embedding rows differ


def test_output_head_is_tied_to_sensor_embedding():
    model = SensorGPT(tiny_config())
    assert model.head.weight is model.tok_embed.weight
    total = sum(p.numel() for p in model.parameters())
    assert count_parameters(model) == total      # tied weights counted once


def test_causality_future_tokens_do_not_change_earlier_logits():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    base = model(tokens, hours, days)
    t = 30
    changed = tokens.clone()
    changed[:, t] = (changed[:, t] + 1) % cfg.pad_id      # still a real token
    out = model(changed, hours, days)
    assert torch.allclose(base[:, :t], out[:, :t], atol=1e-6)      # before t: identical
    assert not torch.allclose(base[:, t:], out[:, t:], atol=1e-6)  # from t on: changed


def test_future_time_features_do_not_change_earlier_logits():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    base = model(tokens, hours, days)
    h2 = hours.clone()
    h2[:, 40:] = (h2[:, 40:] + 5) % 24
    out = model(tokens, h2, days)
    assert torch.allclose(base[:, :40], out[:, :40], atol=1e-6)


def test_right_padding_does_not_change_earlier_logits():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    padded = tokens.clone()
    padded[:, 50:] = cfg.pad_id
    a = model(tokens, hours, days)
    b = model(padded, hours, days)
    assert torch.allclose(a[:, :50], b[:, :50], atol=1e-6)


def test_pad_embedding_starts_at_zero():
    cfg = tiny_config()
    model = SensorGPT(cfg)
    assert torch.count_nonzero(model.tok_embed.weight[cfg.pad_id]) == 0


def test_initial_loss_is_close_to_log_vocab_size():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    loss = lm_loss(model(tokens, hours, days), targets, cfg.pad_id).item()
    assert abs(loss - math.log(cfg.vocab_size)) < 0.15


def test_loss_ignores_pad_targets():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    logits = model(tokens, hours, days)
    targets_pad = targets.clone()
    targets_pad[:, 40:] = cfg.pad_id
    expected = torch.nn.functional.cross_entropy(
        logits[:, :40].reshape(-1, cfg.vocab_size), targets[:, :40].reshape(-1))
    assert torch.allclose(lm_loss(logits, targets_pad, cfg.pad_id), expected, atol=1e-6)


def test_id_zero_is_a_real_token_and_is_not_ignored():
    # The proof-of-concept used ignore_index=0, which ignores a real sensor token.
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    targets[:, 10] = 0
    logits = model(tokens, hours, days)
    full = lm_loss(logits, targets, cfg.pad_id)
    manual = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    assert torch.allclose(full, manual, atol=1e-6)


def test_window_perplexity_is_exp_of_mean_nll():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    logits = model(tokens, hours, days)
    pp = window_perplexity(logits, targets, cfg.pad_id)
    assert pp.shape == (4,)
    for i in range(4):
        nll = torch.nn.functional.cross_entropy(logits[i], targets[i])
        assert math.isclose(pp[i].item(), math.exp(nll.item()), rel_tol=1e-5)
    assert (pp > 1).all()


def test_window_perplexity_ignores_pad_targets():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    logits = model(tokens, hours, days)
    t2 = targets.clone()
    t2[:, 50:] = cfg.pad_id
    nll = torch.nn.functional.cross_entropy(logits[0, :50], targets[0, :50])
    assert math.isclose(window_perplexity(logits, t2, cfg.pad_id)[0].item(),
                        math.exp(nll.item()), rel_tol=1e-5)


def test_untrained_perplexity_is_about_vocab_size():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, targets = random_batch(cfg)
    pp = window_perplexity(model(tokens, hours, days), targets, cfg.pad_id)
    assert abs(pp.mean().item() - cfg.vocab_size) < 3.0


def test_model_can_overfit_one_batch():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = SensorGPT(cfg)
    tokens, hours, days, targets = random_batch(cfg, B=8, T=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = lm_loss(model(tokens, hours, days), targets, cfg.pad_id)
        first = loss.item() if first is None else first
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


def test_every_parameter_receives_a_gradient():
    cfg = tiny_config()
    model = SensorGPT(cfg)
    tokens, hours, days, targets = random_batch(cfg)
    lm_loss(model(tokens, hours, days), targets, cfg.pad_id).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []


def test_eval_mode_is_deterministic_with_dropout_configured():
    cfg = tiny_config(dropout=0.3)
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    assert torch.equal(model(tokens, hours, days), model(tokens, hours, days))


def test_train_mode_dropout_makes_outputs_differ():
    cfg = tiny_config(dropout=0.3)
    model = SensorGPT(cfg).train()
    tokens, hours, days, _ = random_batch(cfg)
    assert not torch.equal(model(tokens, hours, days), model(tokens, hours, days))


def test_same_seed_gives_identical_models():
    cfg = tiny_config()
    torch.manual_seed(7); a = SensorGPT(cfg).eval()
    torch.manual_seed(7); b = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    assert torch.equal(a(tokens, hours, days), b(tokens, hours, days))


def test_rejects_invalid_inputs():
    cfg = tiny_config()
    model = SensorGPT(cfg).eval()
    tokens, hours, days, _ = random_batch(cfg)
    with pytest.raises(ValueError):
        model(tokens, hours + 24, days)                         # hour out of range
    with pytest.raises(ValueError):
        model(tokens, hours, days + 7)                          # day out of range
    with pytest.raises(ValueError):
        model(tokens + cfg.vocab_size, hours, days)             # token id out of range
    with pytest.raises(ValueError):
        model(*random_batch(cfg, T=65)[:3])                     # longer than block_size
    with pytest.raises(ValueError):
        model(tokens, hours[:, :-1], days)                      # mismatched shapes


def test_config_validation():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=24, pad_id=22, d_model=30, n_heads=4)    # not divisible
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=24, pad_id=24)                           # pad id outside vocab
    with pytest.raises(ValueError):
        make_config(24, 22, "huge")


def test_works_with_tokenizer_output():
    # Run the real tokenizer on a small synthetic CASAS-style file and feed the windows to the model.
    pd = pytest.importorskip("pandas")
    from tokenizer import add_temporal_features, build_vocab, tokenize, create_sequences
    n = 400
    df = pd.DataFrame({
        "sensor": ["Kitchen", "Bedroom", "Bathroom", "OutsideDoor"] * (n // 4),
        "state": ["ON", "OFF"] * (n // 2),
        "timestamp": pd.date_range("2010-01-01", periods=n, freq="7min"),
    })
    df = tokenize(add_temporal_features(df), vocab := build_vocab(df))
    seqs = create_sequences(df, seq_len=64, stride=32)
    cfg = tiny_config(len(vocab), vocab["<PAD>"])
    model = SensorGPT(cfg).eval()
    t = torch.tensor(seqs[0]["tokens"]).unsqueeze(0)
    h = torch.tensor(seqs[0]["hours"]).unsqueeze(0)
    d = torch.tensor(seqs[0]["days"]).unsqueeze(0)
    logits = model(t[:, :-1], h[:, :-1], d[:, :-1])
    assert logits.shape == (1, 63, len(vocab))
    assert window_perplexity(logits, t[:, 1:], cfg.pad_id).shape == (1,)
