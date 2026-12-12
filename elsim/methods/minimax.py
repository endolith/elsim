import numpy as np

from elsim.methods._common import (_all_indices, _get_tiebreak, _no_tiebreak,
                                   _order_tiebreak_keep, _random_tiebreak)
from elsim.methods.condorcet import ranked_election_to_matrix

_tiebreak_map = {'order': _order_tiebreak_keep,
                 'random': _random_tiebreak,
                 None: _no_tiebreak}


def minimax(election, tiebreaker=None):
    """
    Find the winner of a ranked ballot election using Minimax.

    For each candidate, find the pairwise defeat they suffer by the largest
    margin (votes for the opponent minus votes for the candidate).  The
    candidate whose worst defeat is smallest wins. [1]_

    Also known as Simpson-Kramer or the Minimax Condorcet method.  It is a
    Condorcet method: a candidate who beats every opponent has no defeats by a
    positive margin, so they always win.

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
    .. [1] :wikipedia:`Minimax Condorcet method`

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

    A beats B 3-2 and loses to C 2-3, so A's worst defeat is by 1.
    B loses to both by 3-2, so B's worst defeat is also by 1.
    C beats both, so C's worst defeat is by -1 (no defeat).
    C wins:

    >>> minimax(election)
    2

    """
    election = np.asarray(election)
    matrix = ranked_election_to_matrix(election)
    # cast before subtracting: the counts are unsigned, so a - a.T would wrap
    margins = matrix.astype(np.int64) - matrix.T

    # Worst defeat for each candidate: the largest margin anyone beats them by
    worst_defeat = margins.max(axis=0)
    lowest = worst_defeat.min()
    winners = _all_indices(worst_defeat.tolist(), lowest)

    tiebreak = _get_tiebreak(tiebreaker, _tiebreak_map)
    return tiebreak(winners)[0]
