import math
from hybrid_forecasting import GradientBoosting, LSTMForecaster, synthetic_series
from hybrid_forecasting.advanced import DeepARLite, NBEATS, PatchTSTLite, TFTLite
from hybrid_forecasting.features import FEATURE_NAMES, feature_row, make_xy

S = synthetic_series(n=220)

def test_features_no_leakage_shape():
    X, y, ts = make_xy(S)
    assert len(X) == len(y) == len(ts)
    assert len(X[0]) == len(FEATURE_NAMES) == 13
    assert feature_row(S, 50)[0] == S[49]  # lag1 is strictly past

def test_gbt_learns():
    X, y, _ = make_xy(S)
    m = GradientBoosting(n_trees=60).fit(X[:150], y[:150])
    pred = m.predict(X[150:])
    mae = sum(abs(a - p) for a, p in zip(y[150:], pred)) / len(pred)
    assert mae < 8.0

def test_lstm_loss_decreases():
    m = LSTMForecaster(epochs=6).fit(S)
    assert m.loss_history[-1] < m.loss_history[0]
    assert math.isfinite(m.predict_next(S))

def test_advanced_models_train_and_predict():
    for cls in (PatchTSTLite, NBEATS, DeepARLite, TFTLite):
        m = cls(epochs=2).fit(S)
        assert len(m.loss_history) == 2
        assert math.isfinite(m.predict_next(S)), cls.__name__
        assert len(m.forecast(S, 3)) == 3

def test_deepar_distribution():
    m = DeepARLite(epochs=2).fit(S)
    mu, sigma = m.predict_distribution(S)
    assert sigma > 0 and math.isfinite(mu)

def test_tft_gate_weights_sum_to_one():
    m = TFTLite(epochs=1).fit(S)
    m.predict_next(S)
    assert abs(sum(m.last_gate_weights) - 1.0) < 1e-6
    assert len(m.last_gate_weights) == 3
