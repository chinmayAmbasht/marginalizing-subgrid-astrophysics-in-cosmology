"""
Order-preserving parallel map over INDEPENDENT units. Scheduling only -- no numerical effect.

The engine uses `pmap` wherever it loops over units that do not depend on each other: the training suites of a
Stage 1 round, the leave-one-suite-out folds, the (marginalization set, fold) pairs of the ladder, and so on.

PK_NPAR unset or 1 -> the plain serial list comprehension (bitwise the same result as without this module).
PK_NPAR = N > 1    -> a fork Pool of up to N workers. The unit function and its items are placed in a module global
                      before the fork, so workers inherit compiled forms (sympy lambdas are not picklable); only the
                      index goes out and only the result comes back. Results are returned in INPUT ORDER, so every
                      downstream reduction (sums, tie-broken max, sigma_fold) runs over exactly the same ordered
                      values as the serial path.
Inside a worker, pmap is serial (no nested pools).
"""
import multiprocessing as mp
import os

# (function, items) of the pmap call in progress; set just before forking so the workers inherit it
_CTX = None
# True inside a pool worker; makes nested pmap calls serial
_IN_WORKER = False


def npar() -> int:
    """
    Number of worker processes to use, from the PK_NPAR environment variable.

    Returns
    -------
    n_workers   ::  int
                    PK_NPAR (at least 1); 1 inside a pool worker, or if PK_NPAR is not an integer
    """
    if _IN_WORKER or mp.current_process().daemon:     # daemonic (outer Pool) workers cannot fork children
        return 1
    try:
        return max(1, int(os.environ.get("PK_NPAR", "1")))
    except ValueError:
        return 1


def _init():
    """
    Pool initializer: mark the process as a worker so that pmap calls inside it run serially.

    Returns
    -------
    None
    """
    global _IN_WORKER
    _IN_WORKER = True


def _call(i):
    """
    Worker task: apply the inherited function to item i of the inherited item list.

    Parameters
    ----------
    i           ::  int
                    index into the items of the current pmap call

    Returns
    -------
    result      ::  object
                    fn(items[i])
    """
    fn, items = _CTX
    return fn(items[i])


def pmap(fn, items):
    """
    Apply fn to every item, in parallel when PK_NPAR > 1, and return the results in input order.

    Parameters
    ----------
    fn          ::  callable
                    function of one item; may be a lambda or a closure (it is inherited by fork, never pickled)

    items       ::  iterable
                    independent work units

    Returns
    -------
    results     ::  list
                    [fn(item) for item in items], in the same order
    """
    items = list(items)
    n = min(npar(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    global _CTX
    # store (fn, items) in the module global for the forked workers; restore the previous value afterwards so
    # that a pmap called from inside fn (serial there) cannot clobber an outer call
    prev, _CTX = _CTX, (fn, items)
    try:
        with mp.get_context("fork").Pool(n, initializer=_init) as pool:
            # chunksize=1: one unit per task, since units can differ a lot in run time
            return pool.map(_call, range(len(items)), chunksize=1)
    finally:
        _CTX = prev
