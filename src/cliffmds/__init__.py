"""cliffmds: Clifford-adapted qudit quantum MDS codes under dephasing and erasure.

Companion code to the preprint "Clifford-adapted qudit quantum MDS codes under dephasing
and erasure" (M. Sahraei). Everything is exact finite-field arithmetic; no Monte Carlo.
"""
from .codes import (PolyCode, directions, direction_name, level_matrix, polynomial_frame,
                    unadapted_frame, vandermonde)
from .distance import (check_rs_structure, erasure_distance, erasure_distance_bruteforce,
                       is_mds_level, kernel_min_weight, mds_profile, restricted_distance)
from .channel import INF, LeadingCoefficient, logical_error, site_probabilities
from .search import find_levels12_permutation, mds_profile_counts
from .subfield import (css_subfield_upper_bound, nontrivial_logicals, subfield_distance,
                       subfield_distance_from_profile)

__version__ = "0.1.0"
__all__ = [
    "PolyCode", "directions", "direction_name", "level_matrix", "polynomial_frame", "unadapted_frame",
    "vandermonde", "check_rs_structure", "erasure_distance", "erasure_distance_bruteforce",
    "is_mds_level", "kernel_min_weight", "mds_profile", "restricted_distance", "INF",
    "LeadingCoefficient", "logical_error", "site_probabilities",
    "find_levels12_permutation", "mds_profile_counts", "css_subfield_upper_bound",
    "nontrivial_logicals", "subfield_distance", "subfield_distance_from_profile",
]
