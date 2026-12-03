"""nlpgg: nonlinear public goods games - dynamics, fitting and diagnostics.

Companion code to Archetti, Scheuring & Yu, "A Primer on Nonlinear Public Goods".
"""
from . import benefits, dynamics, fit, founders, frequency, gore2009, llm_agents, theory, wellmixed
from .benefits import make_benefit
from .dynamics import (benefit_gradient, critical_cost, equilibria, gradient,
                       mean_fitness, phase_table, stable_interior_equilibria)
from .fit import (compare_models, conclusion_map, fit_benefit_curve, fit_mean_fitness,
                  fit_type_fitness, profile_group_size)
from .fit import fit_relative_fitness, relative_fitness_curve, type_fitness_from_competition
from .frequency import fit_frequency_change, rest_points_from_frequencies

__version__ = "0.1.0"
