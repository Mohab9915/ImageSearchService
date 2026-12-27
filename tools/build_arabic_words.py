import gzip
import math
import sys
from pathlib import Path

from wordfreq import get_frequency_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imagesearch.text_lexicon import WORDS_FILE, is_arabic, tokens

scores = {}
for spelling, frequency in get_frequency_dict("ar").items():
    parts = tokens(spelling)
    if len(parts) == 1 and is_arabic(parts[0]) and 3 <= len(parts[0]) <= 12:
        scores[parts[0]] = max(math.log10(frequency) + 9, scores.get(parts[0], 0))
words = sorted(
    word for word, score in scores.items()
    if score >= 2.5 and not (word.startswith("و") and scores.get(word[1:], 0) >= score)
)
WORDS_FILE.write_bytes(gzip.compress("\n".join(words).encode(), 9, mtime=0))
print(len(words))
