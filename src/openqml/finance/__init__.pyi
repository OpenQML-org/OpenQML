"""Type stubs for openqml.finance (quantum-classical hybrid finance modules)."""

from typing import Any

from . import copula as copula
from . import credit_risk as credit_risk
from . import df_dro as df_dro
from . import dropin as dropin
from . import pricing as pricing
from . import quantum as quantum
from . import quantum_greeks as quantum_greeks
from . import quantum_portfolio as quantum_portfolio
from . import quantum_risk as quantum_risk
from . import rough_vol_iqae as rough_vol_iqae

from .df_dro import BoundedSpectrumPolicy as BoundedSpectrumPolicy
from .quantum_portfolio import CardinalityPortfolioResult as CardinalityPortfolioResult
from .quantum import CardinalityProblem as CardinalityProblem
from .quantum import CardinalityQAOAPlan as CardinalityQAOAPlan
from .copula import CopulaFitResult as CopulaFitResult
from .df_dro import DeadzoneProjectionPlan as DeadzoneProjectionPlan
from .df_dro import DeadzoneProjectionResult as DeadzoneProjectionResult
from .df_dro import DecisionFocusedWDROPlan as DecisionFocusedWDROPlan
from .rough_vol_iqae import IQAEResult as IQAEResult
from .rough_vol_iqae import IterativeQuantumAmplitudeEstimator as IterativeQuantumAmplitudeEstimator
from .credit_risk import Obligor as Obligor
from .pricing import PayoffOraclePlan as PayoffOraclePlan
from .dropin import PortfolioAllocation as PortfolioAllocation
from .quantum import PortfolioDecision as PortfolioDecision
from .quantum import PortfolioSamples as PortfolioSamples
from .quantum import PortfolioSelection as PortfolioSelection
from .dropin import QuantAlphaSignal as QuantAlphaSignal
from .dropin import QuantBacktestSummary as QuantBacktestSummary
from .dropin import QuantPortfolioOptimizer as QuantPortfolioOptimizer
from .dropin import QuantRiskEstimator as QuantRiskEstimator
from .quantum_greeks import QuantumBarrierPricer as QuantumBarrierPricer
from .quantum_greeks import QuantumBarrierResult as QuantumBarrierResult
from .quantum_greeks import QuantumBasketPricer as QuantumBasketPricer
from .quantum_greeks import QuantumBasketResult as QuantumBasketResult
from .copula import QuantumCopulaConfig as QuantumCopulaConfig
from .copula import QuantumCopulaPlan as QuantumCopulaPlan
from .credit_risk import QuantumCreditRiskEstimator as QuantumCreditRiskEstimator
from .credit_risk import QuantumCreditRiskResult as QuantumCreditRiskResult
from .quantum_greeks import QuantumGreeksEstimator as QuantumGreeksEstimator
from .quantum_greeks import QuantumGreeksResult as QuantumGreeksResult
from .quantum_greeks import QuantumOptionSpec as QuantumOptionSpec
from .quantum_risk import QuantumTailRiskEstimator as QuantumTailRiskEstimator
from .quantum_risk import QuantumTailRiskResult as QuantumTailRiskResult
from .quantum_portfolio import RQAOAResult as RQAOAResult
from .quantum_portfolio import RecursiveQAOAPlan as RecursiveQAOAPlan
from .dropin import RiskSnapshot as RiskSnapshot
from .rough_vol_iqae import RoughBergomiParams as RoughBergomiParams
from .rough_vol_iqae import RoughBergomiQuantumPricer as RoughBergomiQuantumPricer
from .rough_vol_iqae import RoughVolPricingReport as RoughVolPricingReport
from .quantum import SelectionResult as SelectionResult
from .df_dro import WDROResult as WDROResult
from .quantum_portfolio import WSCAOQAResult as WSCAOQAResult
from .quantum_portfolio import WarmStartCVaRQAOAPlan as WarmStartCVaRQAOAPlan
from .quantum_portfolio import WarmStartState as WarmStartState
from .rough_vol_iqae import black_scholes_implied_vol as black_scholes_implied_vol
from .rough_vol_iqae import black_scholes_price as black_scholes_price
from .quantum_risk import build_distribution_circuit as build_distribution_circuit
from .quantum_greeks import build_lognormal_circuit as build_lognormal_circuit
from .quantum_risk import build_payoff_circuit as build_payoff_circuit
from .credit_risk import build_vasicek_credit_circuit as build_vasicek_credit_circuit
from .rough_vol_iqae import chernoff_hoeffding_interval as chernoff_hoeffding_interval
from .rough_vol_iqae import clopper_pearson_interval as clopper_pearson_interval
from .df_dro import deadzone_projection_vjp as deadzone_projection_vjp
from .quantum_portfolio import optimize_cardinality_portfolio as optimize_cardinality_portfolio
from .df_dro import solve_deadzone_projection as solve_deadzone_projection
from .quantum_portfolio import warm_start_relaxation as warm_start_relaxation

from .quantum_greeks import QuantumJumpDiffusionPricer as QuantumJumpDiffusionPricer
from .quantum_greeks import QuantumJumpDiffusionResult as QuantumJumpDiffusionResult
from .quantum_greeks import QuantumLookbackPricer as QuantumLookbackPricer
from .quantum_greeks import QuantumLookbackResult as QuantumLookbackResult

from .quantum_greeks import QuantumRainbowPricer as QuantumRainbowPricer
from .quantum_greeks import QuantumRainbowResult as QuantumRainbowResult

from .quantum_greeks import QuantumAutocallablePricer as QuantumAutocallablePricer
from .quantum_greeks import QuantumAutocallableResult as QuantumAutocallableResult

from .quantum_greeks import QuantumHestonPricer as QuantumHestonPricer
from .quantum_greeks import QuantumHestonResult as QuantumHestonResult
from .quantum_greeks import QuantumCreditCVAPricer as QuantumCreditCVAPricer
from .quantum_greeks import QuantumCreditCVAResult as QuantumCreditCVAResult
from .quantum_greeks import QuantumSABRPricer as QuantumSABRPricer
from .quantum_greeks import QuantumSABRResult as QuantumSABRResult
from .quantum_greeks import QuantumBermudanPricer as QuantumBermudanPricer
from .quantum_greeks import QuantumBermudanResult as QuantumBermudanResult
from .quantum_greeks import QuantumVarianceSwapPricer as QuantumVarianceSwapPricer
from .quantum_greeks import QuantumVarianceSwapResult as QuantumVarianceSwapResult
from .quantum_greeks import QuantumVasicekBondPricer as QuantumVasicekBondPricer
from .quantum_greeks import QuantumVasicekBondResult as QuantumVasicekBondResult

__all__: tuple[str, ...]
