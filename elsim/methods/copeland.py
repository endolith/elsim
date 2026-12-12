import numpy as np

from elsim.methods._common import (_all_indices, _get_tiebreak, _no_tiebreak,
                                   _order_tiebreak_keep, _random_tiebreak)
from elsim.methods.condorcet import ranked_election_to_matrix

_tiebreak_map = {'order': _order_tiebreak_keep,
                 'random': _random_tiebreak,
                 None: _no_tiebreak}


def copeland(election, tiebreaker=None):
    """
    Find the winner of a ranked ballot election using Copeland's method.

    Each candidate scores one point for every opponent they beat by a pairwise
    majority, and loses one point for every opponent who beats them.  The
    highest-scoring candidate wins. [1]_

    This is a Condorcet method: when a candidate beats every other candidate
    head-to-head, they always have the unique highest score and win.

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
    .. [1] :wikipedia:`Copeland's method`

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

    A beats B and loses to C, scoring 0.  B loses to both, scoring -2.
    C beats both, scoring 2, and is the winner:

    >>> copeland(election)
    2

    """
    election = np.asarray(election)
    matrix = ranked_election_to_matrix(election)

    wins = (matrix > matrix.T).sum(axis=1)
    losses = (matrix.T > matrix).sum(axis=1)
    scores = (wins - losses).tolist()

    highest = max(scores)
    winners = _all_indices(scores, highest)

    tiebreak = _get_tiebreak(tiebreaker, _tiebreak_map)
    return tiebreak(winners)[0]
