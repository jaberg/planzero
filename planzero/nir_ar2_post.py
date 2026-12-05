import datetime

from .blog import BlogPost, BlogStatus


class LinTrend(BlogPost):
    """
    This post introduces a purely-predictive probabilistic model called the Linear Trends model.
    The key mathematical assumption in this model is that
    annual emissions curves have a slope, and the slope typically changes smoothly.
    The Linear Trends model has the property that near-term predictions are more precise and certain,
    and longer-term predictions are less precise and less certain.
    PlanZero infers from NIR data how smoothly to model each region-sector-gas combination.
    Unlike the Static Normals model which has served as the baseline model to date,
    the Linear Trends model makes plausible near-term forecasts.
    """

    def __init__(self):
        super().__init__(
            date=datetime.date(2026, 11, 23),
            title='Linear Trend Modelling of NIR-2025',
            url_filename="2026-11-23-lintrend",
            author="James Bergstra",
            status=BlogStatus.Draft,
            )
