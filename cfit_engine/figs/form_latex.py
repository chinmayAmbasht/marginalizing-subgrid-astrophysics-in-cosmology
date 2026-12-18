"""LaTeX of a loop form (a Python expression string) for the PRX tables of the C_fit run.

ctol/figs/make_prx_tables.short_tex works on the regex output of an earlier helper, expr_tex.py; it breaks on the C_fit
forms (negative exponents, sigma_8 written twice escaped, dyadic exponents as long decimals). This module walks the
Python syntax tree instead. (ctol/figs/make_prx_tables.py and expr_tex.py are not part of this release.)

Where it sits: make_prx_appendix_tables_cfit.py (this folder) imports form_latex() to typeset the equation column of
the tables, and paper_figures/tables/make_prx_tables_v4.py uses it through that module for the paper's pool table.
form_latex() is the only entry point; every other function is a helper of it.

How it works: ast.parse turns the expression string into a syntax tree of nodes (ast.Name for a variable, ast.Constant
for a number, ast.BinOp for a binary operation such as a * b or a / b, ast.UnaryOp for a negation, ast.Call for a
function call). latex() walks the tree recursively. Before falling back to the generic rules for sums, products and
powers, it checks whether a division is one of the named functions below (a window W, a bump V or a rescaled tilde
symbol) and writes the short symbol instead. Products and quotients are flattened into one list of numerator factors
and one list of denominator factors, so a chain such as A * x / y * z is written "A x z / y".

Notation (defined in the table caption):
    W(u)   = u^2 / (1 + u^2)                 the window  (X)**2 / (1 + (X)**2)
    W_n(u) = u^n / (1 + u^2)^(n/2)           the window  (X)**n / (1 + (X)**2)**(n/2)
    V_n(v) = v / (1 + v)^n, n = 1, 2         the bumps   X / (1 + X)**n, also when X is the last factor of a product
    tilde sigma = sigma_8 / 0.8, tilde D = D / 0.05, tilde Omega = Omega_m / 0.3, tilde d = D / (0.3 omega_b)
    omega_b = Omega_b / Omega_m, q = f_b / omega_b  (omega_b / f_b is written 1 / q)
Exponents that are dyadic fractions (denominator <= 1024) are written as fractions, e.g. 0.484375 -> 31/64.

Examples (the output is LaTeX math, without the dollar signs; the grouping of the Python expression matters):
    form_latex("A*((k/k0)**2/(1 + (k/k0)**2))")  ->  "A\\,\\allowbreak W(k/k_0)"
    form_latex("A*(k/k0)**2/(1 + (k/k0)**2)")    ->  "A\\,\\allowbreak V_{1}((k/k_0)^{2})"   (the same function)
"""
import ast
from fractions import Fraction

#####################################################################
# Settings
#####################################################################
# LaTeX symbol of each variable or coefficient name that is not written as itself
# (f_b: the halo baryon fraction; Omega_b_over_Omega_m: the cosmic baryon fraction omega_b)
SYMBOL_OF_NAME = {"Omega_b_over_Omega_m": r"\omega_b", "sigma_8": r"\sigma_8", "Omega_m": r"\Omega_m", "f_b": "f_b",
                  "k0": "k_0", "k1": "k_1", "k00": "k_{00}", "A0": "A_0", "b1": "b_1", "b2": "b_2", "q": "q"}
TILDE_OF_RATIO = {("sigma_8", 0.8): r"\tilde{\sigma}",          # name / constant -> rescaled symbol
                  ("D", 0.05): r"\tilde{D}",
                  ("Omega_m", 0.3): r"\tilde{\Omega}"}
MAX_DENOMINATOR = 1024                  # dyadic exponents up to 1/1024 are written as fractions
BREAK = r"\,\allowbreak "               # thin space between factors; a line may break there inside a parbox


def same_node(first, second):
    '''
    Whether two syntax-tree nodes are the same expression.
    ast.dump compares structure and values; note that it tells the constants 2 and 2.0 apart.

    Parameters
    ----------

    first           ::   ast.AST
                         a node

    second          ::   ast.AST
                         a node


    Returns
    -------
    is_same         :   bool
                         True if both dump to the same text
    '''
    return ast.dump(first) == ast.dump(second)


def constant_value(node):
    '''
    The number of a constant node (a negated constant counts), or None.
    Python parses -0.5 as a negation applied to the constant 0.5, hence the second case.

    Parameters
    ----------

    node            ::   ast.AST
                         any node


    Returns
    -------
    value           :   float or None
                         the number, or None if the node is not a number
    '''
    # a plain number (bool is a subclass of int but never appears in a form)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    # -(number), possibly nested
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = constant_value(node.operand)
        if inner is not None:
            return -inner
    return None


def exponent_text(value):
    '''
    An exponent as LaTeX: a fraction if it is dyadic, else a short decimal.

    Parameters
    ----------

    value           ::   float
                         the exponent


    Returns
    -------
    text            :   str
                         e.g. "31/64", "-3/64", "2", "1.37"
    '''
    # the closest fraction with denominator <= 1024; it is dyadic if it equals the value and its denominator is a
    # power of two (d & (d - 1) == 0 exactly for powers of two)
    fraction = Fraction(value).limit_denominator(MAX_DENOMINATOR)
    is_dyadic = abs(float(fraction) - value) < 1e-12 and (fraction.denominator & (fraction.denominator - 1)) == 0
    if fraction.denominator == 1:
        return str(fraction.numerator)
    if is_dyadic:
        return f"{fraction.numerator}/{fraction.denominator}"
    # other exponents: at most 6 significant digits
    return f"{value:g}"


def number_text(value):
    '''
    A constant factor as LaTeX.

    Parameters
    ----------

    value           ::   float
                         the constant


    Returns
    -------
    text            :   str
                         e.g. "0.68", "2"
    '''
    # whole numbers without a decimal point, others with at most 6 significant digits
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def is_one_plus(node, term):
    '''
    Whether node is 1 + term.

    Parameters
    ----------

    node            ::   ast.AST
                         candidate sum

    term            ::   ast.AST
                         the second summand


    Returns
    -------
    matches         :   bool
                         True if node is BinOp(1 + term)
    '''
    # only the order 1 + term is recognised (term + 1 is not)
    return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and constant_value(node.left) == 1.0
            and same_node(node.right, term))


def window_function(node):
    '''
    W(u) or W_n(u) if the division node is a window.

    Parameters
    ----------

    node            ::   ast.BinOp
                         a division


    Returns
    -------
    text            :   str or None
                         the LaTeX, or None if the division is not a named function
    '''
    numerator   = node.left
    denominator = node.right
    # builds the node (argument)**2 with the integer constant 2; the float form (argument)**2.0 is built inline below,
    # because same_node tells 2 and 2.0 apart and forms use both
    square_of   = lambda argument: ast.BinOp(argument, ast.Pow(), ast.Constant(2))

    # W_n: (X)**n / (1 + (X)**2) [n = 2] or (X)**n / (1 + (X)**2)**(n/2)
    if isinstance(numerator, ast.BinOp) and isinstance(numerator.op, ast.Pow):
        argument = numerator.left
        power    = constant_value(numerator.right)
        # n = 2 with an unpowered denominator: the plain window W(X)
        if power == 2.0 and (is_one_plus(denominator, square_of(argument))
                             or is_one_plus(denominator, ast.BinOp(argument, ast.Pow(), ast.Constant(2.0)))):
            return f"W({latex(argument)})"
        # any n with the denominator raised to n/2: the window W_n(X)
        if (power is not None and isinstance(denominator, ast.BinOp) and isinstance(denominator.op, ast.Pow)
                and constant_value(denominator.right) == power / 2
                and (is_one_plus(denominator.left, square_of(argument))
                     or is_one_plus(denominator.left, ast.BinOp(argument, ast.Pow(), ast.Constant(2.0))))):
            return f"W_{{{exponent_text(power)}}}({latex(argument)})"

    return None


def special_function(node):
    '''
    W(u), W_n(u) or V_n(v) if the division node is one of them (a window takes precedence over a bump).

    Parameters
    ----------

    node            ::   ast.BinOp
                         a division


    Returns
    -------
    text            :   str or None
                         the LaTeX, or None if the division is not a named function
    '''
    window = window_function(node)
    if window is not None:
        return window
    # V_n: X / (1 + X)**n
    # only a bump without a prefix factor is a function on its own; prefix * X / (1 + X)**n is split into factors by
    # product_factors
    bump = bump_argument(node)
    if bump is not None and bump[0] is None:
        return f"V_{{{bump[2]}}}({latex(bump[1])})"
    return None


def bump_argument(node):
    '''
    Recognize X / (1 + X)**n (n = 1, 2) and (prefix * X) / (1 + X)**n.

    Parameters
    ----------

    node            ::   ast.BinOp
                         a division


    Returns
    -------
    bump            :   tuple or None
                         (prefix node or None, X, n), or None if the division is not a bump
    '''
    numerator   = node.left
    denominator = node.right
    # the order n: 2 if the denominator is squared, else 1
    if isinstance(denominator, ast.BinOp) and isinstance(denominator.op, ast.Pow) and constant_value(denominator.right) == 2.0:
        base  = denominator.left
        order = 2
    else:
        base  = denominator
        order = 1
    # the base must be 1 + X
    if not (isinstance(base, ast.BinOp) and isinstance(base.op, ast.Add) and constant_value(base.left) == 1.0):
        return None
    argument = base.right
    # numerator X: a bare bump; numerator prefix * X (X the last factor): a bump with a prefix
    if same_node(numerator, argument):
        return None, argument, order
    if isinstance(numerator, ast.BinOp) and isinstance(numerator.op, ast.Mult) and same_node(numerator.right, argument):
        return numerator.left, argument, order
    return None


def tilde_symbol(node):
    '''
    The rescaled symbol (tilde sigma, tilde D, tilde Omega, tilde d) if the division node is one of them.

    Parameters
    ----------

    node            ::   ast.BinOp
                         a division


    Returns
    -------
    text            :   str or None
                         the LaTeX symbol, or None
    '''
    # every tilde symbol is a division by a number
    divisor = constant_value(node.right)
    if divisor is None:
        return None
    # name / constant, e.g. sigma_8 / 0.8
    if isinstance(node.left, ast.Name) and (node.left.id, divisor) in TILDE_OF_RATIO:
        return TILDE_OF_RATIO[(node.left.id, divisor)]
    # tilde d = D / omega_b / 0.3
    left = node.left
    if (divisor == 0.3 and isinstance(left, ast.BinOp) and isinstance(left.op, ast.Div)
            and isinstance(left.left, ast.Name) and left.left.id == "D"
            and isinstance(left.right, ast.Name) and left.right.id == "Omega_b_over_Omega_m"):
        return r"\tilde{d}"
    return None


def product_factors(node):
    '''
    Split a chain of products, quotients and negations into sign, numerator factors and denominator factors.
    Named functions (windows, tilde symbols) stay single factors; a bump with a prefix, prefix * X / (1 + X)**n, becomes
    the prefix's factors times one V_n(X) factor.

    Parameters
    ----------

    node            ::   ast.AST
                         any node


    Returns
    -------
    sign            :   int
                         +1 or -1

    numerator       :   list
                         nodes multiplied in the numerator

    denominator     :   list
                         nodes multiplied in the denominator
    '''
    # -(expression), not a negative number: flip the sign and keep splitting
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and constant_value(node) is None:
        sign, numerator, denominator = product_factors(node.operand)
        return -sign, numerator, denominator
    # a * b: the factor lists of both sides, joined
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_sign, left_numerator, left_denominator = product_factors(node.left)
        right_sign, right_numerator, right_denominator = product_factors(node.right)
        return left_sign * right_sign, left_numerator + right_numerator, left_denominator + right_denominator
    # a bump (not a window): a stand-in call node named V_{n}, which latex() writes as "V_{n}(X)"
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and window_function(node) is None
            and bump_argument(node) is not None):
        prefix, argument, order = bump_argument(node)
        bump_node = ast.Call(func=ast.Name(f"V_{{{order}}}"), args=[argument], keywords=[])
        if prefix is None:
            return 1, [bump_node], []
        sign, numerator, denominator = product_factors(prefix)
        return sign, numerator + [bump_node], denominator
    # a / b that is not a named function: the denominator's factors swap sides
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and special_function(node) is None
            and tilde_symbol(node) is None):
        left_sign, left_numerator, left_denominator = product_factors(node.left)
        right_sign, right_numerator, right_denominator = product_factors(node.right)
        return left_sign * right_sign, left_numerator + right_denominator, left_denominator + right_numerator
    # anything else is a single factor
    return 1, [node], []


def replace_baryon_ratio(numerator, denominator):
    '''
    Write omega_b / f_b as 1 / q and f_b / omega_b as q (q = f_b / omega_b).
    Only the first such pair in the factor lists is replaced.

    Parameters
    ----------

    numerator       ::   list
                         numerator factor nodes

    denominator     ::   list
                         denominator factor nodes


    Returns
    -------
    numerator       :   list
                         numerator factor nodes, with the pair replaced

    denominator     :   list
                         denominator factor nodes, with the pair replaced
    '''
    def position(factors, name):
        '''
        Index of the first factor that is the bare variable name, or None.

        Parameters
        ----------

        factors         ::   list
                             factor nodes

        name            ::   str
                             variable name to look for


        Returns
        -------
        index           :   int or None
                             position in factors, or None if absent
        '''
        for index, factor in enumerate(factors):
            if isinstance(factor, ast.Name) and factor.id == name:
                return index
        return None

    # omega_b up, f_b down: drop omega_b, and f_b becomes q in the denominator (omega_b / f_b = 1 / q)
    omega_up   = position(numerator, "Omega_b_over_Omega_m")
    f_b_down   = position(denominator, "f_b")
    if omega_up is not None and f_b_down is not None:
        numerator   = numerator[:omega_up] + numerator[omega_up + 1:]
        denominator = denominator[:f_b_down] + [ast.Name("q")] + denominator[f_b_down + 1:]
        return numerator, denominator
    # f_b up, omega_b down: f_b becomes q in the numerator, and omega_b is dropped (f_b / omega_b = q)
    f_b_up     = position(numerator, "f_b")
    omega_down = position(denominator, "Omega_b_over_Omega_m")
    if f_b_up is not None and omega_down is not None:
        numerator   = numerator[:f_b_up] + [ast.Name("q")] + numerator[f_b_up + 1:]
        denominator = denominator[:omega_down] + denominator[omega_down + 1:]
    return numerator, denominator


def factor_text(node):
    '''
    One factor of a product, in parentheses if it is a sum.

    Parameters
    ----------

    node            ::   ast.AST
                         the factor


    Returns
    -------
    text            :   str
                         LaTeX
    '''
    text = latex(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return f"({text})"
    return text


def product_text(node):
    '''
    A product or quotient chain as "sign numerator/denominator".

    Parameters
    ----------

    node            ::   ast.AST
                         a Mult, Div or negation node


    Returns
    -------
    text            :   str
                         LaTeX
    '''
    # flatten the chain and write omega_b / f_b with q
    sign, numerator, denominator = product_factors(node)
    numerator, denominator       = replace_baryon_ratio(numerator, denominator)
    # factors joined by a breakable thin space; an empty numerator is 1
    numerator_text = BREAK.join(factor_text(factor) for factor in numerator) or "1"
    # one simple denominator factor (a name, positive number, call or power) needs no parentheses; several factors,
    # or a single sum, product or negation, are put in parentheses
    if not denominator:
        text = numerator_text
    elif len(denominator) == 1 and (not isinstance(denominator[0], (ast.BinOp, ast.UnaryOp))
                                    or isinstance(denominator[0], ast.BinOp) and isinstance(denominator[0].op, ast.Pow)):
        text = f"{numerator_text}/{factor_text(denominator[0])}"
    else:
        text = f"{numerator_text}/({BREAK.join(factor_text(factor) for factor in denominator)})"
    if sign < 0:
        text = "-" + text
    return text


def power_text(node):
    '''
    base^{exponent}, with the exponent as a fraction where it is dyadic and no power for an exponent of 1.

    Parameters
    ----------

    node            ::   ast.BinOp
                         a Pow node


    Returns
    -------
    text            :   str
                         LaTeX
    '''
    # a variable or a tilde symbol is written bare; any other base gets parentheses
    base_text = latex(node.left)
    is_atomic = isinstance(node.left, ast.Name) or (isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Div)
                                                    and tilde_symbol(node.left) is not None)
    if not is_atomic:
        base_text = f"({base_text})"
    # a symbolic exponent is typeset as an expression; a numeric one through exponent_text
    exponent = constant_value(node.right)
    if exponent is None:
        return f"{base_text}^{{{latex(node.right)}}}"
    if exponent == 1.0:
        return base_text
    return f"{base_text}^{{{exponent_text(exponent)}}}"


def latex(node):
    '''
    LaTeX of an expression node.

    Parameters
    ----------

    node            ::   ast.AST
                         any node of a loop form


    Returns
    -------
    text            :   str
                         LaTeX (math mode, without the dollar signs)
    '''
    # the tree root of ast.parse(..., mode="eval")
    if isinstance(node, ast.Expression):
        return latex(node.body)
    # a variable or coefficient
    if isinstance(node, ast.Name):
        return SYMBOL_OF_NAME.get(node.id, node.id)
    # a number, including a negative one
    value = constant_value(node)
    if value is not None:
        return number_text(value)
    # a division: a named function or symbol if it is one, else a quotient chain
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        named = special_function(node) or tilde_symbol(node)
        if named is not None:
            return named
        return product_text(node)
    # a product or a negation: a product chain
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return product_text(node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return product_text(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return power_text(node)
    # a sum or difference; signs are merged so that "a + -b" reads "a-b" and "a - -b" reads "a+b"
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left_text  = latex(node.left)
        right_text = latex(node.right)
        # a - (b + c) keeps its parentheses
        if isinstance(node.op, ast.Sub) and isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
            right_text = f"({right_text})"
        if isinstance(node.op, ast.Add):
            if right_text.startswith("-"):
                return f"{left_text}{right_text}"
            return f"{left_text}+{right_text}"
        if right_text.startswith("-"):
            return f"{left_text}+{right_text[1:]}"
        return f"{left_text}-{right_text}"
    # a function call: standard functions get their LaTeX command (\exp, \log, ...); others, including the V_{n}
    # stand-ins of product_factors, are written as name(arguments)
    if isinstance(node, ast.Call):
        function_name = ast.unparse(node.func)
        arguments = ", ".join(latex(argument) for argument in node.args)
        return rf"\{function_name}({arguments})" if function_name in ("exp", "log", "sin", "cos", "tanh") \
            else f"{function_name}({arguments})"
    raise ValueError(f"no LaTeX rule for {ast.dump(node)}")


def form_latex(expression):
    '''
    LaTeX of a loop form.

    Parameters
    ----------

    expression      ::   str
                         the form as a Python expression (trial_state "expr")


    Returns
    -------
    text            :   str
                         LaTeX (math mode, without the dollar signs)
    '''
    # mode="eval" parses a single expression (not a statement)
    return latex(ast.parse(expression, mode="eval"))
