"""Rebuild the paper figures.

    .venv/bin/python -B -E -s paper_figures/make_all.py                 the plain set, into out/
    .venv/bin/python -B -E -s paper_figures/make_all.py --style repo    the same data figures in the repository's
                                                                        plotting style, into out/repo_style/
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

DATA = ['fig_results_by_property', 'fig_online_vs_uniform', 'fig_curriculum', 'fig_matched_tokenizers', 'fig_pool_heldout',
        'fig_selector_collapse']
OTHER = ['fig_overview_streams', 'fig_regret_pilot', 'fig_overview_flow', 'fig_overview_loop']    # their own look

if __name__ == '__main__':
    repo = sys.argv[1:] == ['--style', 'repo']
    assert repo or not sys.argv[1:], __doc__
    if repo:
        S.use('repo')
    for name in DATA + ([] if repo else OTHER):
        importlib.import_module(name).main()
