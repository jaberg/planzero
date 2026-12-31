import datetime

import numpy as np

from .blog import BlogPost, BlogStatus


class LinTrend(BlogPost):
    """
    This post introduces a purely-predictive probabilistic "Linear Trends" model.
    The key mathematical assumption in this model is that
    annual emissions curves have a slope, and the slope typically changes smoothly.
    The Linear Trends model has the property that near-term predictions are
    more accurate and more certain,
    and longer-term predictions are less precise and less certain.
    Statistical algorithms infer from NIR data how smoothly
    emissions growth tends to change for each region-sector-gas combination.
    Unlike the Static Normals model which has served as the baseline model to date,
    the Linear Trends model makes plausible near-term forecasts.
    """

    def __init__(self):
        super().__init__(
            date=datetime.date(2026, 11, 23),
            title='Linear Trends Modelling of NIR-2025',
            url_filename="2026-11-23-lintrend",
            author="James Bergstra",
            status=BlogStatus.Draft,
            )

    def uncertain_sparkline_matrix_echart(self):
        from .endpoints import completed_prob_registry
        reg = completed_prob_registry()
        site_inference = reg['LinearTrend_2024_12_31']
        rval = site_inference.uncertain_sparkline_matrix_echart(
                "banner_chart",
                v_unit="Mt_CO2e")
        return rval

    def figure_kl_divergence_histogram(self):
        from .endpoints import completed_prob_registry
        from .html import HTML_Matplotlib_Figure
        reg = completed_prob_registry()
        statnorm = reg['Static_Normals_2024_12_31']
        lintrend = reg['LinearTrend_2024_12_31']

        class RVAL(HTML_Matplotlib_Figure):
            def build_figure_plt(self_, plt):
                stats = lintrend.site_model_summary_stats.prenir_2025_m04
                scores = [
                        score
                        for sector_scores in stats.scores_ca.values()
                        for score in sector_scores.values()]
                _, ax = plt.subplots(figsize=(6, 3))
                bins = np.arange(0, 15, .25)
                ax.hist(scores, bins=bins,  alpha=0.5,label="Linear Trends")

                stats = statnorm.site_model_summary_stats.prenir_2025_m04
                scores = [
                        score
                        for sector_scores in stats.scores_ca.values()
                        for score in sector_scores.values()]
                ax.hist(scores, bins=bins, alpha=0.5, label="Static Normals")

                ax.set_xlabel('KL-divergence (poorness-of-fit)')
                ax.set_ylabel('Number of sector-GHG pairs')
                ax.set_title('Linear Trends model: KL-divergence from NIR-2025')
                ax.legend(loc='upper right')
                plt.tight_layout()
        return RVAL()
