import numpy as np

from elsim.methods._common import (_get_tiebreak, _no_tiebreak,
                                   _order_tiebreak_keep, _random_tiebreak)
from elsim.methods.condorcet import ranked_election_to_matrix

_tiebreak_map = {'order': _order_tiebreak_keep,
                 'random': _random_tiebreak,
                 None: _no_tiebreak}


def schulze(election, tiebreaker=None):
    """
    Find the winner of a ranked ballot election using the Schulze method.

    For every ordered pair of candidates, find the strongest path of pairwise
    victories linking them, where a path's strength is its weakest link.  The
    candidate whose strongest path to every opponent is at least as strong as
    that opponent's strongest path back wins. [1]_

    Also known as the beatpath method.  It is a Condorcet method: a candidate
    who beats every opponent has a direct, unbeaten path to each of them.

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
    .. [1] :wikipedia:`Schulze method`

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

    C beats both A and B 3-2, so its path to each is strength 1 while no
    opponent has a path back.  A beats B 3-2, and wins the head-to-head with B:

    >>> schulze(election)
    2

    """
    election = np.asarray(election)
    matrix = ranked_election_to_matrix(election)
    # pairwise counts are unsigned: cast before subtracting (elsim #15)
    margins = matrix.astype(np.int64) - matrix.T
    strength = np.where(margins > 0, margins, 0)

    # Strongest path: Floyd-Warshall over the 'weakest link' semiring
    for k in range(len(strength)):
        strength = np.maximum(strength,
                              np.minimum(strength[:, [k]], strength[[k], :]))

    # A winner's strongest path to every opponent is at least as strong as
    # that opponent's strongest path back
    unbeaten = (strength >= strength.T).all(axis=1)
    winners = np.flatnonzero(unbeaten).tolist()

    tiebreak = _get_tiebreak(tiebreaker, _tiebreak_map)
    return tiebreak(winners)[0]
