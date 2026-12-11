import numpy as np

from conftest import assert_no_look_ahead, assert_trained_without_look_ahead
from ts_weather_forecasting.core import DataView, forecast_times
from ts_weather_forecasting.features import climatology_at, climatology_table
from ts_weather_forecasting.methods.climatology import Climatology


def test_climatology_predicts_the_table_at_the_forecast_times(dataset):
    t0 = dataset.index[2000]
    model = Climatology().fit(DataView.at(dataset, t0))
    np.testing.assert_array_equal(
        model.predict(DataView.at(dataset, t0)),
        climatology_at(model.table, forecast_times(t0)),
    )
    assert_no_look_ahead(model, dataset, t0)


def test_climatology_is_fitted_on_the_view_only(dataset):
    t0 = dataset.index[24 * 200]
    model = Climatology().fit(DataView.at(dataset, t0))
    np.testing.assert_array_equal(
        model.table, climatology_table(dataset["temperature_raw"].loc[:t0])
    )


def test_climatology_is_trained_without_look_ahead(dataset):
    assert_trained_without_look_ahead(Climatology, dataset, dataset.index[24 * 300])
