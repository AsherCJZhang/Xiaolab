import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import romberg
from scipy.integrate import quad
from scipy.integrate import simps
from scipy.integrate import fixed_quad
from scipy.interpolate import CubicSpline

def delta_n_Romberg(lambda_data, kappa_data, lambda_values):
    """
    lambda_data, kappa_data: 数组，波长和κ的数据（将会被用于差值拟合以预测更多的κ）
    lambda_values:数组，想要计算Δn的波长
    """
    lambda_min = np.min(lambda_values) 
    lambda_max = np.max(lambda_values)
    kappa_lambda = CubicSpline(lambda_data, kappa_data, extrapolate=True)
    kappa_data[kappa_data < 0] = 0
    def int_Romberg(lambda_, lambda_min, lambda_max, epsilon=1e-9):
        def integrand(lambda_prime):
            if np.abs(lambda_prime - lambda_) < epsilon:
                return 0  # 避免 lambda_prime = lambda_ 的奇点
            return kappa_lambda(lambda_prime) / (lambda_prime * (1 - (lambda_prime / lambda_)**2))

        # Romberg 积分法，分段积分以避开奇点
        integral_1 = romberg(integrand, lambda_min, lambda_ - epsilon, tol=1e-6, rtol=1e-6, divmax=10)
        integral_2 = romberg(integrand, lambda_ + epsilon, lambda_max, tol=1e-6, rtol=1e-6, divmax=10)

        integral = integral_1 + integral_2

        return (2 / np.pi) * integral

    # 计算 delta_n
    delta_ns = []
    for l in lambda_values:
        try:
            delta_ns.append(int_Romberg(l, lambda_min, lambda_max))
        except Exception as e:
            delta_ns.append(np.nan)  # 如果积分出错，用 NaN 填充
    return delta_ns

def delta_n_quad(lambda_data, kappa_data, lambda_values):
    """
    lambda_data, kappa_data: 数组，波长和κ的数据（将会被用于差值拟合以预测更多的κ）
    lambda_values:数组，想要计算Δn的波长
    """
    
    lambda_min = np.min(lambda_values) 
    lambda_max = np.max(lambda_values)
    kappa_data[kappa_data < 0] = 0
    kappa_lambda = CubicSpline(lambda_data, kappa_data, extrapolate=True)
    
    def delta_n(lambda_, lambda_min, lambda_max, epsilon=1e-5):
        def integrand(lambda_prime):
            if np.abs(lambda_prime - lambda_) < epsilon:
                return 0  # 跳过 lambda_prime 接近 lambda_ 的区域
    #         return (lambda_prime * kappa(lambda_prime)) / (lambda_prime**2 - lambda_**2)
            return kappa_lambda(lambda_prime) / (lambda_prime * (1 - (lambda_prime / lambda_)**2))

        # 使用quad积分方法，分割积分区间，跳过奇点
        integral_1, error_1 = quad(integrand, lambda_min, lambda_ - epsilon)
        integral_2, error_2 = quad(integrand, lambda_ + epsilon, lambda_max)

        integral = integral_1 + integral_2

        return (2 / np.pi) * integral

        # 计算 Δn(λ) 
    delta_ns = [delta_n(l, lambda_min, lambda_max) for l in lambda_values]
    return delta_ns

def delta_n_simps(lambda_data, kappa_data, lambda_values):
    lambda_min = np.min(lambda_values)
    lambda_max = np.max(lambda_values)
    kappa_data[kappa_data < 0] = 0
    kappa_lambda = CubicSpline(lambda_data, kappa_data, extrapolate=True)

    def delta_n(lambda_):
        lambda_primes = np.linspace(lambda_min, lambda_max, 1000)  # 更密集的样本点
        integrand = np.zeros_like(lambda_primes)

        for i, lambda_prime in enumerate(lambda_primes):
            if lambda_prime != lambda_:
                integrand[i] = kappa_lambda(lambda_prime) / (lambda_prime * (1 - (lambda_prime / lambda_)**2))

        # 使用辛普森法进行积分
        integral = simps(integrand, lambda_primes)
        return (2 / np.pi) * integral

    delta_ns = [delta_n(l) for l in lambda_values]
    return delta_ns

def delta_n_fixedquad(lambda_data, kappa_data, lambda_values, n_gauss=10):
    lambda_min = np.min(lambda_values)
    lambda_max = np.max(lambda_values)
    kappa_data[kappa_data < 0] = 0
    kappa_lambda = CubicSpline(lambda_data, kappa_data, extrapolate=True)

    def delta_n(lambda_):
        def integrand(lambda_prime):
            # 将 lambda_ 和 lambda_prime 都变成数组以便逐元素计算
            with np.errstate(divide='ignore', invalid='ignore'):
                result = np.where(
                    np.abs(lambda_prime - lambda_) < 1e-5, 
                    0, 
                    kappa_lambda(lambda_prime) / (lambda_prime * (1 - (lambda_prime / lambda_)**2))
                )
            return result

        # 使用高斯-勒让德积分法
        integral_1, _ = fixed_quad(integrand, lambda_min, lambda_ - 1e-5, n=n_gauss)
        integral_2, _ = fixed_quad(integrand, lambda_ + 1e-5, lambda_max, n=n_gauss)

        integral = integral_1 + integral_2
        return (2 / np.pi) * integral

    delta_ns = [delta_n(l) for l in lambda_values]
    return delta_ns


def delta_n_trapz(lambda_data, kappa_data, lambda_values, n_points=1000):
    lambda_min = np.min(lambda_values)
    lambda_max = np.max(lambda_values)
    kappa_data[kappa_data < 0] = 0
    kappa_lambda = CubicSpline(lambda_data, kappa_data, extrapolate=True)

    def delta_n(lambda_):
        lambda_primes = np.linspace(lambda_min, lambda_max, n_points)
        integrand = np.zeros_like(lambda_primes)

        for i, lambda_prime in enumerate(lambda_primes):
            if np.abs(lambda_prime - lambda_) < 1e-5:
                integrand[i] = 0  # 跳过奇点
            else:
                integrand[i] = kappa_lambda(lambda_prime) / (lambda_prime * (1 - (lambda_prime / lambda_)**2))

        # 使用复合梯形法进行积分
        integral = np.trapz(integrand, lambda_primes)
        return (2 / np.pi) * integral

    delta_ns = [delta_n(l) for l in lambda_values]
    return delta_ns

