import datetime

from .nir_ar2_model import LinearTrend_ScenarioModel
from .prob import SiteInference


class LinearTrend_2024_12_31(SiteInference):
    """Emissions per province and territory,
    and per greenhouse gas, modelled as
    time-varying normal distributions,
    whose mean changes from year to year according a growth
    amount.
    The growth amount itself is modelled as changing randomly from year to year
    according to a zero-mean normal distribution.
    National totals are modelled as the sums of provincial
    and territorial totals.
    """

    include_in_registry:bool = True

    def __init__(self):
        self.data_cutoff = datetime.date(year=2024, month=12, day=31)
        # registry_name = (
        #         f'StaticNormals_data-cutoff'
        #         f'-{data_cutoff.year}'
        #         f'-{data_cutoff.month}'
        #         f'-{data_cutoff.day}'
        #         '_lfy-2050')
        registry_name = 'LinearTrend_2024_12_31'
        scenario_model = LinearTrend_ScenarioModel(
                data_cutoff=self.data_cutoff,
                last_forecast_year=2050,
                )
        super().__init__(
                scenario_model_registry_name=registry_name,
                scenario_model=scenario_model)

    def one_line_description(self) -> str:
        return "Locally Linear trend estimates"

    @property
    def show_on_models_page(self) -> bool:
        return True

    @property
    def show_prediction_quality(self):
        assert self.scenario_model.data_cutoff == datetime.date(year=2024, month=12, day=31)
        return True

    def challenge_result_url(self, challenge_name) -> str:
        if challenge_name in (
                'PreNIR_2025_m04',
                'NetZero_2050',
                ):
            return f'/models/{self.scenario_model_registry_name}/#{challenge_name}'
        else:
            return ''

    @property
    def pretty_name(self) -> str:
        return 'Linear Trend (data-cutoff: 2024-12-31)'

    @property
    def posts_developing_this_page(self) -> list[str]:
        return [
                #'StaticNormals', # 2026-06-28
                #'ProbabilisticNIR2025', # 2026-05-20
                ]
