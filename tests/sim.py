"""Симулятор панелей «дата × гео» с известным ответом для тестов и демонстраций."""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/geo-test-marketing/scripts"))
from geo_tools import GeoPanel  # noqa: E402


def simulate_panel(G=40, T=180, seed=0, start="2026-01-05", geo_noise=0.08, ar=0.5, common_sd=0.05,
                   trend_sd=0.0, size_sigma=1.0, weekly=0.15, base=1000.0):
    rng = np.random.default_rng(seed)
    size = base * rng.lognormal(0, size_sigma, G)
    t = np.arange(T)
    season = 1 + weekly * np.sin(2 * np.pi * t / 7)
    common = np.zeros(T)
    for i in range(1, T):
        common[i] = 0.7 * common[i - 1] + rng.normal(0, common_sd)
    u = np.zeros((T, G))
    eps = rng.normal(0, geo_noise, (T, G))
    for i in range(1, T):
        u[i] = ar * u[i - 1] + eps[i]
    gtrend = rng.normal(0, trend_sd, G)[None, :] * (t[:, None] / T)
    Y = size[None, :] * season[:, None] * np.exp(common[:, None] + u + gtrend)
    dates = np.datetime64(start, "D") + np.arange(T)
    return GeoPanel(dates, [f"g{j:02d}" for j in range(G)], Y, "revenue")
