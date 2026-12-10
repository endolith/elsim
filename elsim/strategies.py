"""
Implements various strategies.

These take collections of utilities as inputs and return collections of
ballots that voters cast for a voting method.
"""
import numpy as _np


def honest_rankings(utilities):
    """
    Convert utilities into rankings using honest strategy.

    Parameters
    ----------
    utilities : array_like
        A 2D collection of utilities.

        Rows represent voters, and columns represent candidate IDs.
        Higher utility numbers mean greater approval of that candidate by that
        voter.

    Returns
    -------
    election : array_like
        A collection of ranked ballots.
        Rows represent voters and columns represent rankings, from best to
        worst, with no tied rankings.
        Each cell contains the ID number of a candidate, starting at 0.

        For example, if a voter ranks Curie > Avogadro > Bohr, the ballot line
        would read ``[2, 0, 1]`` (with IDs in alphabetical order).

    Examples
    --------
    Generate an election with 4 voters and 3 candidates:

    >>> from elsim.elections import random_utilities
    >>> utilities = random_utilities(4, 3, random_state=1984)  # for doctest
    >>> utilities
    array([[0.19746307, 0.00903803, 0.78376658],
           [0.08090381, 0.50265116, 0.55887602],
           [0.74867306, 0.21977523, 0.12586929],
           [0.64267652, 0.15365841, 0.77633876]])

    Here, Voter 3 prefers Candidate 2, then 0, then 1, as we can see when
    converted to rankings:

    >>> honest_rankings(utilities)
    array([[2, 0, 1],
           [2, 1, 0],
           [0, 1, 2],
           [2, 0, 1]], dtype=uint8)
    """
    n_cands = utilities.shape[1]

    # 255 candidates is plenty for real elections, so we'll limit it there and
    # use uint8 to save memory.
    if n_cands > 255:
        raise ValueError('Maximum number of candidates is 255')

    # Higher utilities for a voter are ranked first (earlier in row)
    return _np.argsort(utilities)[:, ::-1].astype(_np.uint8)


def honest_normed_scores(utilities, max_score=5):
    """
    Convert utilities into scores using honest (but normalized) strategy.

    Given a set of utilities for each voter-candidate pair, each voter is
    modeled as giving their favorite candidate a maximum score, least favorite
    candidate a minimum score, and proportional scores in between.

    Parameters
    ----------
    utilities : array_like
        A 2D collection of utilities.

        Rows represent voters, and columns represent candidate IDs.
        Higher utility numbers mean greater approval of that candidate by that
        voter.

    max_score : int, optional
        The highest score on the ballot. If `max_score` = 3, the possible
        scores are 0, 1, 2, 3.

    Returns
    -------
    election : ndarray
        A 2D collection of score ballots.

        Rows represent voters, and columns represent candidate IDs.
        A cell contains a high score if that voter approves of that candidate,
        or low score if they disapprove

    Examples
    --------
    Voter 0 loves Candidates A (index 0) and B (index 1), but hates C (2).
    Voter 1 dislikes A, likes B, and loves C.
    Voter 2 hates A, and is lukewarm about B and C.

    >>> utilities = [[1.0, 1.0, 0.0],
    ...              [0.1, 0.8, 1.0],
    ...              [0.0, 0.5, 0.5],
    ...              ]

    Each voter fills out a 0-5 Score ballot with their favorite and least
    favorite scored at the max and min:

    >>> honest_normed_scores(utilities, max_score=5)
    array([[5, 5, 0],
           [0, 4, 5],
           [0, 5, 5]], dtype=uint8)

    """
    # Slide every voter's minimum utility to 0
    normed = utilities - _np.amin(utilities, axis=1)[:, _np.newaxis]

    # If a ballot is all 0, suppress 0/0 warning.
    # astype(_np.uint8) will convert NaN back to 0.
    with _np.errstate(invalid='ignore'):
        # Normalize every voter's maximum utility to 1
        normed /= _np.amax(normed, axis=1)[:, _np.newaxis]

        # Normalize every voter's maximum score to max_score
        normed *= max_score

        scores = _np.around(normed).astype(_np.uint8)

    # Quantize to discrete scale
    return scores


def approval_optimal(utilities):
    """
    Convert utilities to optimal approval voting ballots.

    Given a set of utilities for each voter-candidate pair, each voter is
    modeled as maximizing their expected utility, by approving any candidate
    that exceeds their mean utility over all candidates. [1]_

    Parameters
    ----------
    utilities : array_like
        A 2D collection of utilities.

        Rows represent voters, and columns represent candidate IDs.
        Higher utility numbers mean greater approval of that candidate by that
        voter.

    Returns
    -------
    election : ndarray
        A 2D collection of approval ballots.

        Rows represent voters, and columns represent candidate IDs.
        A cell contains 1 if that voter approves of that candidate,
        otherwise 0.

    References
    ----------
    .. [1] S. Merrill III, "A Comparison of Efficiency of Multicandidate
       Electoral Systems", American Journal of Political Science, vol. 28,
       no. 1, p. 26, 1984.  :doi:`10.2307/2110786`

    Examples
    --------
    Voter 0 loves Candidates A (index 0) and B (index 1), but hates C (2).
    Voter 1 dislikes A, likes B, and loves C.
    Voter 2 hates A, and is lukewarm about B and C.

    >>> utilities = [[1.0, 1.0, 0.0],
    ...              [0.1, 0.8, 1.0],
    ...              [0.0, 0.5, 0.5],
    ...              ]

    Each voter optimally chooses their approval threshold based on their mean
    utility:
    Voter 0 approves A and B.
    Voter 1 approves B and C.
    Voter 2 approves B and C.

    >>> approval_optimal(utilities)
    array([[1, 1, 0],
           [0, 1, 1],
           [0, 1, 1]], dtype=uint8)

    """
    means = _np.mean(utilities, 1)
    approvals = (utilities > means[:, _np.newaxis]).astype(_np.uint8)
    return approvals


def vote_for_k(utilities, k):
    """
    Convert utilities to approval voting ballots, approving top k candidates.

    Given a set of utilities for each voter-candidate pair, each voter is
    modeled as voting for the top `k` candidates. [1]_

    Parameters
    ----------
    utilities : array_like
        A 2D collection of utilities.

        Rows represent voters, and columns represent candidate IDs.
        Higher utility numbers mean greater approval of that candidate by that
        voter.
    k : int or 'half'
        The number of candidates approved of by each voter, or 'half' to make
        the number dependent on the number of candidates.  If a negative int,
        then vote for ``n - k`` candidates, where ``n`` is the total number.

    Returns
    -------
    election : ndarray
        A 2D collection of approval ballots.

        Rows represent voters, and columns represent candidate IDs.
        A cell contains 1 if that voter approves of that candidate,
        otherwise 0.

    References
    ----------
    .. [1] Weber, Robert J. (1978). "Comparison of Public Choice Systems".
       Cowles Foundation Discussion Papers. Cowles Foundation for Research in
       Economics. No. 498. https://cowles.yale.edu/publications/cfdp/cfdp-498

    Examples
    --------
    Voter 0 loves Candidates A (index 0) and B (index 1), but hates C (2).
    Voter 1 dislikes A, likes B, and loves C.
    Voter 2 hates A, and is lukewarm about B and C.

    >>> utilities = [[1.0, 1.0, 0.0],
    ...              [0.1, 0.8, 1.0],
    ...              [0.0, 0.5, 0.5],
    ...              ]

    Each voter approves of their top-two candidates:
    Voter 0 approves A and B.
    Voter 1 approves B and C.
    Voter 2 approves B and C.

    >>> vote_for_k(utilities, 2)
    array([[1, 1, 0],
           [0, 1, 1],
           [0, 1, 1]], dtype=uint8)

    """
    utilities = _np.asarray(utilities)
    n_cands = utilities.shape[1]
    if k == 'half':
        # "It is interesting to observe that the vote-for-k and vote-for-(n-k)
        # voting systems are equally effective."
        # So for 7 candidates, we could use either k=4 or k=3 (= 7//2)
        # TODO: Though this seems only true with infinite voters?
        k = n_cands // 2
    elif -n_cands < k < 0:
        k = n_cands + k
    elif not 0 < k < n_cands:
        raise ValueError(f'k of {k} not possible with {n_cands} candidates')

    # Efficiently get indices of top k candidates for each voter
    # https://stackoverflow.com/a/23734295/125507
    # TODO: How are tied utilities handled, such as top 2 with 3 tied? Random?
    top_k = _np.argpartition(utilities, -k, axis=1)[:, -k:]

    # Create blank ballots
    approvals = _np.zeros(utilities.shape, _np.uint8)

    # Fill in approvals
    # TODO: Not sure if this is the most efficient way
    approvals[_np.arange(len(approvals))[:, _np.newaxis], top_k] = 1
    return approvals


def approval_ballots(n_cands):
    """
    Enumerate every approval ballot for a given number of candidates.

    Useful when a voter has to evaluate the whole ballot space, for instance
    when maximising expected utility against a belief about the other voters.

    Parameters
    ----------
    n_cands : int
        The number of candidates in the election.

    Returns
    -------
    ballots : ndarray
        A 2D collection of approval ballots, of shape
        ``(2 ** n_cands, n_cands)``.

        Rows represent ballots, and columns represent candidate IDs.
        A cell contains 1 if that ballot approves of that candidate,
        otherwise 0.

    Examples
    --------
    With two candidates there are four possible approval ballots, from
    approving nobody to approving everybody:

    >>> approval_ballots(2)
    array([[0, 0],
           [0, 1],
           [1, 0],
           [1, 1]], dtype=uint8)

    A three-candidate election has eight:

    >>> approval_ballots(3).shape
    (8, 3)
    """
    ids = _np.arange(2 ** n_cands, dtype=_np.uint32)
    shifts = _np.arange(n_cands - 1, -1, -1)
    return ((ids[:, _np.newaxis] >> shifts) & 1).astype(_np.uint8)


def frontrunner_ballots(utilities):
    """
    Convert utilities to approval ballots that back the better front-runner.

    The two candidates with the most approval support (by the honest rule
    :func:`approval_optimal`) are treated as the ones in contention.  Each
    voter then places their approval threshold between those two: they approve
    their preferred front-runner and every candidate they like at least as
    much. [1]_

    Unlike a threshold placed above the *worse* front-runner, this can never
    produce an empty ballot: a voter whose favourite is the weaker of the two
    front-runners still approves that favourite, which weakly dominates
    abstaining.

    Parameters
    ----------
    utilities : array_like
        A 2D collection of utilities.

        Rows represent voters, and columns represent candidate IDs.
        Higher utility numbers mean greater approval of that candidate by that
        voter.

    Returns
    -------
    election : ndarray
        A 2D collection of approval ballots.

        Rows represent voters, and columns represent candidate IDs.
        A cell contains 1 if that voter approves of that candidate,
        otherwise 0.

    References
    ----------
    .. [1] W. D. Smith, "Approval yields Condorcet winners in practice",
       2006. https://www.rangevoting.org/AppCW.html

    Examples
    --------
    Candidates 0 and 2 have the most approval support, so they are the
    front-runners:

    >>> utilities = [[1.0, 0.0, 0.3],
    ...              [0.9, 0.1, 0.4],
    ...              [0.2, 0.0, 0.8],
    ...              ]

    Voters 0 and 1 prefer Candidate 0, so they approve only Candidate 0.
    Voter 2 prefers Candidate 2, the weaker front-runner overall, so they
    approve Candidate 2 rather than abstaining.

    >>> frontrunner_ballots(utilities)
    array([[1, 0, 0],
           [1, 0, 0],
           [0, 0, 1]], dtype=uint8)
    """
    utilities = _np.asarray(utilities, dtype=float)
    # Cast first: approval_optimal returns uint8, and negating an unsigned
    # array wraps (2 -> 254), which would sort the least-approved candidate
    # first.
    support = approval_optimal(utilities).sum(0).astype(_np.int64)
    top_two = _np.argsort(-support, kind='stable')[:2]

    # Each voter's threshold sits between the two front-runners, which is their
    # utility for whichever of the two they prefer.
    preferred = _np.where(utilities[:, top_two[0]] >= utilities[:, top_two[1]],
                          top_two[0], top_two[1])
    threshold = utilities[_np.arange(len(utilities)), preferred]
    return (utilities >= threshold[:, _np.newaxis]).astype(_np.uint8)


__all__ = [
    'approval_ballots',
    'approval_optimal',
    'frontrunner_ballots',
    'honest_normed_scores',
    'honest_rankings',
    'vote_for_k',
]
