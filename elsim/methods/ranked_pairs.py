import numpy as np

from elsim.methods._common import (_get_tiebreak, _no_tiebreak,
                                   _order_tiebreak_keep, _random_tiebreak)
from elsim.methods.condorcet import ranked_election_to_matrix

_tiebreak_map = {'order': _order_tiebreak_keep,
                 'random': _random_tiebreak,
                 None: _no_tiebreak}


def _reaches(adj, src, dst):
    """True if there is a directed path from src to dst in adj."""
    seen = {src}
    stack = [src]
    while stack:
        node = stack.pop()
        if node == dst:
            return True
        for nxt in np.flatnonzero(adj[node]):
            if nxt not in seen:
                seen.add(int(nxt))
                stack.append(int(nxt))
    return False


def ranked_pairs(election, tiebreaker=None):
    """
    Find the winner of a ranked ballot election using Ranked Pairs (Tideman).

    Consider every pairwise contest, strongest victory margin first.  Lock in
    each victory unless it would contradict a victory already locked (that is,
    unless it would create a cycle).  The candidate who is not beaten by any
    locked pair wins. [1]_

    It is a Condorcet method: a candidate who beats every opponent has all of
    their contests locked, so nothing can be locked against them.

    Parameters
    ----------
    election : array_like
        A collection of ranked ballots.
        Rows represent voters and columns represent rankings, from best to
        worst, with no tied rankings.
        Each cell contains the ID number of a candidate, starting at 0.

        For example, if a voter ranks Curie > Avogadro > Bohr, the ballot line
        would read ``[2, 0, 1]`` (with IDs in alphabetical order).
    tiebreaker : {'random', 'order', None}, optional
        If there is a tie, and `tiebreaker` is ``'random'``, a random finalist
        is returned.
        If 'order', the lowest-ID tied candidate is returned.
        By default, ``None`` is returned for ties.

    Returns
    -------
    winner : {int, None}
        The ID number of the winner, or ``None`` for an unbroken tie.

    References
    ----------
    .. [1] :wikipedia:`Ranked pairs`

    Examples
    --------
    Label some candidates:

    >>> A, B, C = 0, 1, 2

    Specify the ballots for the 5 voters:

    >>> election = [[A, C, B],
    ...             [A, C, B],
    ...             [B, C, A],
    ...             [B, C, A],
    ...             [C, A, B],
    ...             ]

    C beats both A and B 3-2, so both contests are locked first and C is
    unbeaten:

    >>> ranked_pairs(election)
    2

    """
    election = np.asarray(election)
    matrix = ranked_election_to_matrix(election)
    # pairwise counts are unsigned: cast before subtracting (elsim #15)
    margins = matrix.astype(np.int64) - matrix.T
    ncands = margins.shape[0]

    contests = []
    for a in range(ncands):
        for b in range(a + 1, ncands):
            if margins[a, b] > margins[b, a]:
                contests.append((margins[a, b] - margins[b, a], a, b))
            elif margins[b, a] > margins[a, b]:
                contests.append((margins[b, a] - margins[a, b], b, a))
    # strongest first; ties broken deterministically by candidate ID
    contests.sort(key=lambda c: (-c[0], c[1], c[2]))

    locked = np.zeros((ncands, ncands), dtype=bool)
    for _, winner, loser in contests:
        if not _reaches(locked, loser, winner):
            locked[winner, loser] = True

    unbeaten = np.flatnonzero(~locked.any(axis=0)).tolist()

    tiebreak = _get_tiebreak(tiebreaker, _tiebreak_map)
    return tiebreak(unbeaten)[0]
