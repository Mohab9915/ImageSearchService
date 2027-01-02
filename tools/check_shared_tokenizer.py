"""Fail the build if the two text models stop tokenizing identically.

`imagesearch.text_embedding` loads one tokenizer for both, which is only
correct while they agree. The checkpoints are pinned but transformers is not,
so check the versions actually being shipped. Needs the cached models, no
network.

    python tools/check_shared_tokenizer.py
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from imagesearch.config import (
    TEXT_MODEL, TEXT_MODEL_REVISION, TEXT_RERANK_MODEL, TEXT_RERANK_REVISION,
)

SAMPLES = [
    "فستان أحمر طويل", "عصارة يدوية ٣٤٫٥ ₪", "ID-01329 فستان ناعم", "Product D",
    "  two  spaces ", "tab\tnew\nline\r\n", "ﷺ \u200fمرحبا\u200f", "e\u0301 é ﬁ ½ ①",
    "😀👩‍👩‍👧 emoji", "", "a\u00a0b", "ـــ", "ＦＵＬＬ width", "\u200b\ufeffx",
    "<mask> <s> </s> <pad>", "mask<mask>x", "query: خلاط", "passage: blender",
]
PIPELINE = ("normalizer", "pre_tokenizer", "model", "post_processor", "decoder")


def main() -> None:
    shared = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_MODEL_REVISION)
    ranker = AutoTokenizer.from_pretrained(TEXT_RERANK_MODEL, revision=TEXT_RERANK_REVISION)
    first, second = (json.loads(item.backend_tokenizer.to_str()) for item in (shared, ranker))
    for part in PIPELINE:
        assert first[part] == second[part], f"tokenizers differ in {part}"
    options = dict(padding=True, truncation=True, max_length=256)
    for phrase in SAMPLES:
        pairs = [phrase] * len(SAMPLES), SAMPLES
        assert dict(shared(*pairs, **options)) == dict(ranker(*pairs, **options)), (
            f"tokenizers differ on {phrase!r}")
    print("text models share one tokenizer: ok")


if __name__ == "__main__":
    main()
