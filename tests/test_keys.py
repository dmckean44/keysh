"""Key names, Camelot codes and key relations (no audio needed)."""
import keysh as K


def test_tables():
    assert len(K.KEYS) == len(K.SHORT) == len(K.CAMELOT) == 24
    assert len(set(K.CAMELOT)) == 24
    pairs = {'C major': '8B', 'A minor': '8A', 'G major': '9B', 'E minor': '9A', 'F# major': '2B', 'Eb minor': '2A',
             'Db major': '3B', 'Bb minor': '3A', 'F major': '7B', 'D minor': '7A'}
    for k, c in pairs.items():
        assert K.CAMELOT[K.KEYS.index(k)] == c, k


def test_related():
    for k, rel, par in (('A minor', 'C major', 'A major'), ('C major', 'A minor', 'C minor'),
                        ('E minor', 'G major', 'E major'), ('B major', 'G# minor', 'B minor')):
        r, p = K.related(K.KEYS.index(k))
        assert (K.KEYS[r], K.KEYS[p]) == (rel, par), k
    for i in range(24):                      # relative of the relative is the key itself
        assert K.related(K.related(i)[0])[0] == i


def test_ties_and_rounding():
    import numpy as np
    p = np.full(24, (1 - 2 * 0.178430001) / 22)
    p[9 + 12], p[4 + 12] = 0.178430001, 0.178430004    # A minor vs E minor: equal after 5-decimal rounding
    e = K.KeyEstimate.from_probs(p)
    assert e.key == 'E minor'                          # first in KEYS order among the rounded maxima (E < A)
    q = np.asarray(e.probabilities)
    order = np.argsort(-q, kind='stable')
    assert K.KEYS[order[0]] == e.key and order[1] != order[0]


def test_confidence_order_on_rounded_tie():
    import numpy as np
    p = np.full(24, (1.0 - 0.178449 - 0.178451) / 22)
    p[16], p[22] = 0.178449, 0.178451                 # both round to 0.17845
    e = K.KeyEstimate.from_probs(p)
    q = np.asarray(e.probabilities)
    j = int(np.argsort(-q, kind='stable')[1])
    assert e.confidence >= round(float(q[j]), 4)
