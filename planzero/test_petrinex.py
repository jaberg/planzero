import pandas as pd

from .enums import PT
from .petrinex import ActivityID, FacilityType, Month, ProductID, VolumeSummary


def test_volume_summary_skips_redacted_volumes():
    df = pd.DataFrame({
        'ActivityID': ['VENT', 'VENT', 'VENT'],
        'ProductID': ['GAS', 'GAS', 'GAS'],
        'ReportingFacilityType': ['BT', 'BT', 'BT'],
        'ReportingFacilityID': ['SK BT 1', 'SK BT 2', 'SK BT 3'],
        'Volume': ['1.5', '***', '2.0'],
    })
    vsum = VolumeSummary.new_from_df(2022, Month.January, PT.SK, df)
    assert vsum.volume_by_activity == {
        ActivityID.Vent: {ProductID.Gas: {FacilityType.Battery: 3.5}}}
