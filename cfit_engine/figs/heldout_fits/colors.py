"""Colour schemes for the held-out fits figure.

Edit this file to try a scheme:
    ACTIVE_SCHEME  name of the scheme that fig_heldout_fits_cfit.py uses by default
    SCHEMES        name -> dict with
                       boxes        three colours for the held-out boxes at the 10th, 50th and 90th percentiles of
                                    S(k = 9.92 h/Mpc): strongly, moderately and weakly suppressed (order matters)
                       legend_line  colour of the solid/dashed line samples in the legend
                       loss_text    colour of the L_MAP / L_0 text in each panel
Add a scheme by adding an entry; `fig_heldout_fits_cfit.py --scheme all` writes one figure per scheme for a
side-by-side comparison.
Any matplotlib colour works: hex "#RRGGBB", a named colour, or a grey level such as "0.3".

Where it sits: fig_heldout_fits_cfit.py (this folder) imports this module and calls scheme(); the paper's held-out
fits figure (paper_figures/heldout_fits/fig_heldout_fits_v4.py) draws through that script and so uses ACTIVE_SCHEME.
The figure keeps one meaning per line style for every scheme: data points with error bars, solid line = per-box MAP,
dashed line = zero-shot prediction; only the colours change.
"""

#####################################################################
# Settings
#####################################################################
ACTIVE_SCHEME = "ibm_contrast"          # the scheme of the paper figure

# every scheme: boxes = [strongly, moderately, weakly suppressed box]; legend_line and loss_text are grey levels

SCHEMES = {
    # warm sequential, dark to light (brown to light orange): order reads as suppression strength
    "ember":      {"boxes": ["#7F2704", "#D94801", "#FDAE6B"], "legend_line": "0.25", "loss_text": "0.25"},
    # Paul Tol's muted qualitative scheme (rose, sand, green), colour-blind safe
    "tol_muted":  {"boxes": ["#882255", "#DDAA33", "#117733"], "legend_line": "0.25", "loss_text": "0.25"},
    # Okabe-Ito without the blues (vermillion, bluish green, reddish purple); the money plot uses the same palette
    "okabe_ito":  {"boxes": ["#D55E00", "#009E73", "#CC79A7"], "legend_line": "0.25", "loss_text": "0.25"},
    # viridis sampled at 0.15, 0.55, 0.85 (purple, teal, yellow-green), perceptually uniform
    "viridis":    {"boxes": ["#482677", "#1F968B", "#B8DE29"], "legend_line": "0.25", "loss_text": "0.25"},
    # print-safe grey levels, dark to light
    "ink":        {"boxes": ["0.05", "0.40", "0.68"], "legend_line": "0.25", "loss_text": "0.25"},
    # plum sequential, dark to light
    "plum":       {"boxes": ["#49006A", "#AE017E", "#F768A1"], "legend_line": "0.25", "loss_text": "0.25"},
    # earth tones (dark brown, ochre, olive)
    "earth":      {"boxes": ["#543005", "#BF812D", "#6B8E23"], "legend_line": "0.25", "loss_text": "0.25"},
    # magma sampled at 0.20, 0.50, 0.78 (deep purple, magenta, salmon), perceptually uniform
    "magma":      {"boxes": ["#3B0F70", "#B73779", "#FD9668"], "legend_line": "0.25", "loss_text": "0.25"},
    # inferno sampled at 0.15, 0.50, 0.80 (indigo, crimson, amber), perceptually uniform, prints well in grey
    "inferno":    {"boxes": ["#2B0B57", "#BC3754", "#FCA50A"], "legend_line": "0.25", "loss_text": "0.25"},
    # red sequential (YlOrRd), dark to light
    "crimson":    {"boxes": ["#970026", "#F74327", "#FEBA55"], "legend_line": "0.25", "loss_text": "0.25"},
    # green sequential (Greens), dark to light
    "forest":     {"boxes": ["#005321", "#2F974E", "#86CC85"], "legend_line": "0.25", "loss_text": "0.25"},
    # copper, dark to light (brown, tan, peach): a single warm hue, close to sepia
    "copper":     {"boxes": ["#4F3220", "#BD784C", "#FFBE79"], "legend_line": "0.25", "loss_text": "0.25"},
    # muted hand-picked earth palette (terracotta, sage, ochre), qualitative
    "terracotta": {"boxes": ["#B5523B", "#5E8C6A", "#D9A441"], "legend_line": "0.25", "loss_text": "0.25"},
    # brown-teal diverging ends (BrBG) with a sand middle: strongest and weakest suppression contrast most
    "brbg":       {"boxes": ["#804A09", "#DEC17B", "#1A7E76"], "legend_line": "0.25", "loss_text": "0.25"},
    # greys with one red accent for the most suppressed box
    "ink_red":    {"boxes": ["#B2182B", "0.35", "0.65"], "legend_line": "0.25", "loss_text": "0.25"},
    # CARTO "SunsetDark" (plum, rose, peach)
    "sunset":     {"boxes": ["#7C1D6F", "#E34F6F", "#FAA476"], "legend_line": "0.25", "loss_text": "0.25"},
    # CARTO "BurgYl" (burgundy, coral, sand)
    "burgyl":     {"boxes": ["#70284A", "#DC7176", "#F5BA98"], "legend_line": "0.25", "loss_text": "0.25"},
    # Paul Tol's vibrant scheme without its blues (red, orange, teal), colour-blind safe
    "tol_vibrant": {"boxes": ["#CC3311", "#EE7733", "#009988"], "legend_line": "0.25", "loss_text": "0.25"},
    # PuOr ends and middle (brown-orange, light orange, lavender)
    "puor":       {"boxes": ["#A85206", "#FCB761", "#8073AC"], "legend_line": "0.25", "loss_text": "0.25"},
    # PiYG ends with a darker pink middle (magenta, pink, leaf green)
    "piyg":       {"boxes": ["#A80D66", "#D978A9", "#569927"], "legend_line": "0.25", "loss_text": "0.25"},
    # PRGn ends and middle (purple, lilac, green)
    "prgn":       {"boxes": ["#591465", "#A887B8", "#26823E"], "legend_line": "0.25", "loss_text": "0.25"},
    # hand-picked: olive, rust, gold
    "olive_rust": {"boxes": ["#556B2F", "#B7472A", "#E1B16A"], "legend_line": "0.25", "loss_text": "0.25"},
    # near-black, amber, light grey: one warm accent between two neutrals
    "charcoal_amber": {"boxes": ["0.12", "#D08C1A", "0.68"], "legend_line": "0.25", "loss_text": "0.25"},
    # olive-green sequential, dark to light
    "moss":       {"boxes": ["#3A4D1F", "#7C8F3A", "#C2C97E"], "legend_line": "0.25", "loss_text": "0.25"},
    # wine sequential, dark to light
    "wine":       {"boxes": ["#4A0E2E", "#9E2B5E", "#E08FB0"], "legend_line": "0.25", "loss_text": "0.25"},
    # rose-gold, muted (aubergine, dusty rose, blush)
    "rose_gold":  {"boxes": ["#6D2E46", "#A26769", "#D5A99F"], "legend_line": "0.25", "loss_text": "0.25"},
    # IBM Design Library colour-blind-safe palette (#648FFF #785EF0 #DC267F #FE6100 #FFB000)
    # purple, magenta, gold (no blue)
    "ibm":        {"boxes": ["#785EF0", "#DC267F", "#FFB000"], "legend_line": "0.25", "loss_text": "0.25"},
    # magenta, orange, gold: the warm end of the palette
    "ibm_warm":   {"boxes": ["#DC267F", "#FE6100", "#FFB000"], "legend_line": "0.25", "loss_text": "0.25"},
    # purple, orange, gold
    "ibm_contrast": {"boxes": ["#785EF0", "#FE6100", "#FFB000"], "legend_line": "0.25", "loss_text": "0.25"},
    # the palette's own blue end: ultramarine, purple, magenta
    "ibm_cool":   {"boxes": ["#648FFF", "#785EF0", "#DC267F"], "legend_line": "0.25", "loss_text": "0.25"},
    # the previous blue scheme, kept for reference
    "blues_old":  {"boxes": ["#56B4E9", "#0072B2", "#08306B"], "legend_line": "0.30", "loss_text": "0.25"},
}


def scheme(name=None):
    '''
    One colour scheme. An unknown name stops with an error that lists the available names.

    Parameters
    ----------

    name            ::   str or None
                         key of SCHEMES; None selects ACTIVE_SCHEME


    Returns
    -------
    colours         :   dict
                         boxes (list of 3 colours), legend_line, loss_text
    '''
    chosen = ACTIVE_SCHEME if name is None else name
    assert chosen in SCHEMES, f"unknown scheme {chosen}; choose from {sorted(SCHEMES)}"
    return SCHEMES[chosen]
