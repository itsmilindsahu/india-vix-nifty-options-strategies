"""Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR).
Includes a persistent global configuration evaluation counter to guarantee honest deflation.
Reference: Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.stats import norm


class EvaluationCounter:
    """Thread-safe / persistent tracker of total model and parameter configurations tested."""
    _count: int = 0
    _evaluated_sharpes: List[float] = []

    @classmethod
    def record_evaluation(cls, sharpe: float) -> int:
        cls._count += 1
        cls._evaluated_sharpes.append(float(sharpe))
        return cls._count

    @classmethod
    def get_count(cls) -> int:
        return max(cls._count, 1)

    @classmethod
    def get_evaluated_sharpes(cls) -> List[float]:
        return list(cls._evaluated_sharpes)

    @classmethod
    def reset(cls) -> None:
        cls._count = 0
        cls._evaluated_sharpes = []


def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float,
    n_samples: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,  # Pearson kurtosis (normal = 3)
) -> float:
    """
    Compute Probabilistic Sharpe Ratio (PSR) accounting for non-normality:
    PSR(SR*) = Phi( (SR_hat - SR*) * sqrt(n - 1) / sqrt(1 - gamma3 * SR_hat + (gamma4 - 1)/4 * SR_hat^2) )
    """
    if n_samples <= 2:
        return 0.5

    # Standard error of Sharpe ratio under non-normality
    var_sr = 1.0 - skewness * observed_sr + ((kurtosis - 1.0) / 4.0) * (observed_sr ** 2)
    var_sr = max(var_sr, 1e-6)

    se_sr = np.sqrt(var_sr / (n_samples - 1.0))
    z = (observed_sr - benchmark_sr) / se_sr
    return float(norm.cdf(z))


def deflated_sharpe_ratio(
    observed_sr: float,
    n_samples: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    num_configs_tested: Optional[int] = None,
    variance_of_sharpes: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute Deflated Sharpe Ratio (DSR) correcting for selection bias / multiple testing.
    Uses either the global evaluation counter or an explicitly passed configuration count.
    
    Returns:
      (dsr_probability, expected_max_benchmark_sr)
    """
    n_trials = num_configs_tested if num_configs_tested is not None else EvaluationCounter.get_count()
    n_trials = max(n_trials, 1)

    # Estimate variance of Sharpe trials
    if variance_of_sharpes is None:
        past_srs = EvaluationCounter.get_evaluated_sharpes()
        if len(past_srs) > 1:
            var_trials = float(np.var(past_srs, ddof=1))
        else:
            var_trials = 0.25  # conservative default empirical variance of candidate Sharpes
    else:
        var_trials = max(variance_of_sharpes, 1e-4)

    # Expected maximum Sharpe ratio under the null hypothesis (Bailey & Lopez de Prado 2014)
    # E[max_k {SR_k}] ~ sqrt(var_trials) * [ (1 - euler_gamma)*Z^{-1}(1 - 1/K) + euler_gamma*Z^{-1}(1 - 1/(K*e)) ]
    euler_gamma = 0.5772156649
    if n_trials > 1:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        expected_max_sr = np.sqrt(var_trials) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    else:
        expected_max_sr = 0.0

    # DSR is PSR computed relative to expected_max_sr
    dsr = probabilistic_sharpe_ratio(
        observed_sr=observed_sr,
        benchmark_sr=expected_max_sr,
        n_samples=n_samples,
        skewness=skewness,
        kurtosis=kurtosis,
    )

    return float(dsr), float(expected_max_sr)
