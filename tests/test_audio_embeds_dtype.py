"""The prompt keeps the model's dtype when the log-Mel features are float32.

Run with:
    python tests/test_audio_embeds_dtype.py
or:
    pytest tests/test_audio_embeds_dtype.py
"""

import mlx.core as mx
from mlx.utils import tree_map_with_path

from mlx_voxtral.configuration_voxtral import VoxtralConfig
from mlx_voxtral.modeling_voxtral import VoxtralForConditionalGeneration

AUDIO_TOKEN = 24


def tiny_model(dtype, embed_dtype=None):
    """A real model, a few parameters wide, cast as load_voxtral_model casts:
    every weight to `dtype` except embed_tokens, which keeps `embed_dtype`."""
    config = VoxtralConfig(
        audio_config=dict(
            hidden_size=8, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=4,
            num_mel_bins=4, max_source_positions=4,
        ),
        text_config=dict(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=8,
            vocab_size=64,
        ),
        audio_token_id=AUDIO_TOKEN,
    )
    model = VoxtralForConditionalGeneration(config)
    model.update(tree_map_with_path(
        lambda path, p: p.astype(
            embed_dtype or dtype if "embed_tokens" in path else dtype),
        model.parameters(),
    ))
    return model


def merged(model):
    features = mx.random.normal((1, 4, 8))  # float32, as the processor returns
    input_ids = mx.array([[1, AUDIO_TOKEN, 2]])
    return model._merge_input_embeddings(input_ids=input_ids, input_features=features)


def test_a_bf16_model_keeps_the_prompt_in_bf16():
    assert merged(tiny_model(mx.bfloat16)).dtype == mx.bfloat16


def test_mixed_dtypes_still_promote_to_float32():
    # load_voxtral_model's default: float16 weights, bf16 embed_tokens. The
    # features stay float32 there, as before.
    model = tiny_model(mx.float16, embed_dtype=mx.bfloat16)
    assert merged(model).dtype == mx.float32


if __name__ == "__main__":
    test_a_bf16_model_keeps_the_prompt_in_bf16()
    test_mixed_dtypes_still_promote_to_float32()
    print("All tests passed.")
