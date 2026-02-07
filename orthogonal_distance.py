import numpy as np
from scipy.optimize import root_scalar, minimize_scalar


def calculate_orthogonal_distance_to_curve(
    p1_points,
    p2_points,
    curve_func,
    *,
    search_width=3.0,
    tol=1e-6,
    max_iter=50,
    x_low=None,
    x_high=None,
):
    """
    Orthogonal distance from (p1, p2) points to the curve p1 = curve_func(p2).
    """
    p1_points = np.asarray(p1_points, dtype=float)
    p2_points = np.asarray(p2_points, dtype=float)

    if p1_points.shape != p2_points.shape:
        raise ValueError("p1_points and p2_points must have the same shape")

    def df_dt(t, h=1e-8):
        return (curve_func(t + h) - curve_func(t - h)) / (2.0 * h)

    N = p1_points.size
    distances = np.empty(N, dtype=float)

    for k, (p1, p2) in enumerate(zip(p1_points, p2_points)):
        def g(t):
            return (t - p2) + (curve_func(t) - p1) * df_dt(t)

        bracket_low = p2 - search_width
        bracket_high = p2 + search_width
        if x_low is not None:
            bracket_low = max(bracket_low, x_low)
        if x_high is not None:
            bracket_high = min(bracket_high, x_high)
        bracket = (bracket_low, bracket_high)
        root_found = False
        t_star = np.nan

        try:
            if np.sign(g(bracket[0])) != np.sign(g(bracket[1])):
                sol = root_scalar(
                    g, bracket=bracket, method="brentq", xtol=tol, maxiter=max_iter
                )
                if sol.converged:
                    t_star = sol.root
                    root_found = True
        except Exception:
            pass

        if not root_found:
            def d2(t):
                return (curve_func(t) - p1) ** 2 + (t - p2) ** 2

            res = minimize_scalar(
                d2, bracket=bracket, method="brent", options={"xtol": tol, "maxiter": max_iter}
            )
            t_star = res.x if res.success else p2

        p1_star = curve_func(t_star)
        dist = np.hypot(p1 - p1_star, p2 - t_star)
        dx = p2 - t_star
        dy = p1 - p1_star
        tangent = np.array([1.0, df_dt(t_star)])
        normal = np.array([-tangent[1], tangent[0]])
        sign = np.sign(dx * normal[0] + dy * normal[1])
        dist *= sign
        if x_high is not None and p2 > x_high:
            dist = abs(dist)
        distances[k] = dist

    return distances


def J20_sf_p1(p2):
    """Curve function: p1 = -1.57 * p2**2 + 0.53 * p2 - 0.48"""
    return -1.57 * p2**2 + 0.53 * p2 - 0.48
