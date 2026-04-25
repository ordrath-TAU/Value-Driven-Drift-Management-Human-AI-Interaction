# ==========================================
# models.py
# Contains the mathematical helper functions
# and the DualMemoryObserver class.
# ==========================================

import numpy as np
import scipy.stats as stats
from scipy.special import loggamma, digamma

def get_beta_params(mu, sigma):
    """Calculates Beta distribution parameters alpha and beta from mean and std."""
    if sigma <= 0 or sigma >= np.sqrt(mu * (1 - mu)):
        return 1, 1
    nu = ((mu * (1 - mu)) / (sigma ** 2)) - 1
    alpha = mu * nu
    beta = (1 - mu) * nu
    return alpha, beta

class DualMemoryObserver:
    """
    Dual-Memory Bayesian Observer tracking both Global (accumulated)
    and Working (windowed) memory of AI performance.
    """
    def __init__(self, prior_mean, prior_std, window_size, recency_factor):
        self.prior_mean = prior_mean
        self.prior_std = prior_std

        # --- INITIALIZATION ---
        self.prior_alpha, self.prior_beta = get_beta_params(prior_mean, prior_std)

        # 1. GLOBAL MEMORY (Accumulated Trust)
        self.global_alpha = self.prior_alpha
        self.global_beta = self.prior_beta

        # 2. WORKING MEMORY (Sliding Window)
        self.window_alpha = self.prior_alpha
        self.window_beta = self.prior_beta

        # History Storage
        self.window_size = window_size
        self.recency_factor = recency_factor
        self.sample_history = []
        self.window_belief_history = [(self.window_alpha, self.window_beta)]

    def update(self, batch_outcomes):
        """Updates observer state based on new batch outcomes (list of 0s and 1s)."""
        batch_successes = sum(batch_outcomes)
        batch_failures = len(batch_outcomes) - batch_successes

        # --- UPDATE GLOBAL MEMORY (Infinite Accumulation) ---
        self.global_alpha += batch_successes
        self.global_beta += batch_failures

        # --- UPDATE WORKING MEMORY (Sliding Window) ---
        self.sample_history.extend(batch_outcomes)

        # Trim to Window
        if len(self.sample_history) > self.window_size:
            self.sample_history = self.sample_history[-self.window_size:]

        # Calculate Windowed Params (Weighted)
        n = len(self.sample_history)
        if n > 0:
            weights = np.linspace(1.0 - self.recency_factor, 1.0, n)
            w_success = sum(w * x for w, x in zip(weights, self.sample_history))
            w_failure = sum(w * (1-x) for w, x in zip(weights, self.sample_history))

            self.window_alpha = self.prior_alpha + w_success
            self.window_beta = self.prior_beta + w_failure

        # Store snapshot for momentum
        self.window_belief_history.append((self.window_alpha, self.window_beta))

    def get_global_pdf(self, x_axis):
        return stats.beta.pdf(x_axis, self.global_alpha, self.global_beta)

    def get_window_pdf(self, x_axis):
        return stats.beta.pdf(x_axis, self.window_alpha, self.window_beta)

    def _calculate_kl(self, alpha_p, beta_p, alpha_q, beta_q):
        """Standard KL(P || Q)"""
        log_beta_p = loggamma(alpha_p) + loggamma(beta_p) - loggamma(alpha_p + beta_p)
        log_beta_q = loggamma(alpha_q) + loggamma(beta_q) - loggamma(alpha_q + beta_q)

        kl = (log_beta_q - log_beta_p +
              (alpha_p - alpha_q) * digamma(alpha_p) +
              (beta_p - beta_q) * digamma(beta_p) +
              ((alpha_q + beta_q) - (alpha_p + beta_p)) * digamma(alpha_p + beta_p))
        return kl

    def get_trust_metric(self):
        """KPI 1: GLOBAL TRUST (KL vs Prior)"""
        kl = self._calculate_kl(self.global_alpha, self.global_beta, self.prior_alpha, self.prior_beta)
        curr_mean = self.global_alpha / (self.global_alpha + self.global_beta)
        prior_mean = self.prior_alpha / (self.prior_alpha + self.prior_beta)
        sign = 1 if curr_mean >= prior_mean else -1
        return kl * sign

    def get_momentum_metric(self, batch_size):
        """KPI 2: MOMENTUM (Window vs Window-Lag)"""
        steps_back = max(1, int(self.window_size / batch_size))
        current_idx = len(self.window_belief_history) - 1
        lookback_idx = max(0, current_idx - steps_back)

        prev_alpha, prev_beta = self.window_belief_history[lookback_idx]
        kl = self._calculate_kl(self.window_alpha, self.window_beta, prev_alpha, prev_beta)

        curr_mean = self.window_alpha / (self.window_alpha + self.window_beta)
        prev_mean = prev_alpha / (prev_alpha + prev_beta)
        sign = 1 if curr_mean >= prev_mean else -1
        return kl * sign
