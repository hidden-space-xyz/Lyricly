"""Give every word of the lyrics a start and an end."""

from difflib import SequenceMatcher

from ..errors import LyriclyError
from ..script import normalize

GAP_PENALTY = -0.6
SHORTEST = 0.05
PAUSE = 1.0


def match_words(lyrics, heard):
    """Pair two lists of normalized words with a global alignment; returns ``{lyric: heard}`` indices."""
    n, m = len(lyrics), len(heard)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * GAP_PENALTY
    for j in range(1, m + 1):
        score[0][j] = j * GAP_PENALTY
    ratios = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            pair = (lyrics[i - 1], heard[j - 1])
            if pair not in ratios:
                ratios[pair] = SequenceMatcher(None, *pair).ratio()
            score[i][j] = max(score[i - 1][j - 1] + 2 * ratios[pair] - 0.8, score[i - 1][j] + GAP_PENALTY, score[i][j - 1] + GAP_PENALTY)
    i, j, matches = n, m, {}
    while i and j:
        ratio = ratios[(lyrics[i - 1], heard[j - 1])]
        if abs(score[i][j] - (score[i - 1][j - 1] + 2 * ratio - 0.8)) < 1e-9:
            if ratio >= 0.5:
                matches[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif abs(score[i][j] - (score[i - 1][j] + GAP_PENALTY)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return matches


def align(verses, heard):
    """Time the lyrics from the transcription, spreading the words it missed between their neighbours."""
    heard = [word for word in heard if normalize(word["text"])]
    words = [{"text": word["text"]} for verse in verses for word in verse["words"]]
    matches = match_words([normalize(word["text"]) for word in words], [normalize(word["text"]) for word in heard])
    if len(matches) < 0.3 * len(words):
        raise LyriclyError(f"only {len(matches)} of the {len(words)} words of the lyrics were heard in the song; check the lyrics and the language")
    for k, j in matches.items():
        words[k].update(start=heard[j]["start"], end=heard[j]["end"])
    _fill_gaps(words)
    result, k = [], 0
    for verse in verses:
        count = len(verse["words"])
        result.append({"words": words[k : k + count]})
        k += count
    return result


def _fill_gaps(words):
    k = 0
    while k < len(words):
        if "start" in words[k]:
            k += 1
            continue
        stop = k
        while stop < len(words) and "start" not in words[stop]:
            stop += 1
        count = stop - k
        start = words[k - 1]["end"] if k else max(0.0, words[stop]["start"] - 0.2 * count)
        end = words[stop]["start"] if stop < len(words) else start + 0.25 * count
        if end - start < 0.08 * count and k:
            start = (words[k - 1]["start"] + words[k - 1]["end"]) / 2
            words[k - 1]["end"] = start
        step = (end - start) / count
        for q in range(k, stop):
            words[q].update(start=round(start + step * (q - k), 3), end=round(start + step * (q - k + 1), 3), estimated=True)
        k = stop


def consolidate(verses, vocal_start=None, vocal_end=None):
    """Reconcile both timings into one, with ordered words that last until the next one is sung."""
    words = [word for verse in verses for word in verse["words"]]
    starts = [_best_start(word) for word in words]
    ends = [max(word["end"], word.get("forced_end", word["end"])) for word in words]
    if vocal_start is not None:
        starts[0] = vocal_start
        if len(starts) > 1:
            starts[1] = max(starts[1], vocal_start + 0.13)
    for k in range(1, len(starts)):
        starts[k] = max(starts[k], starts[k - 1] + SHORTEST)
    for k, word in enumerate(words):
        end = ends[k]
        if k + 1 < len(words) and starts[k + 1] - end < PAUSE:
            end = starts[k + 1]
        ends[k] = max(end, starts[k] + SHORTEST)
    if vocal_end is not None:
        ends[-1] = max(vocal_end, starts[-1] + SHORTEST)
    result, k = [], 0
    for verse in verses:
        timed = []
        for word in verse["words"]:
            timed.append({"text": word["text"], "start": round(starts[k], 3), "end": round(ends[k], 3)})
            k += 1
        result.append({"words": timed})
    return result


def _best_start(word):
    if "forced_start" not in word:
        return word["start"]
    heard, forced = word["start"], word["forced_start"]
    difference = abs(forced - heard)
    if word.get("estimated"):
        return forced
    if difference <= 0.12:
        return (forced + heard) / 2
    if word["probability"] > 0.9:
        return forced
    return (forced + heard) / 2 if difference > 0.3 else heard
