using System;

namespace NN.Eva
{
    /// <summary>
    /// Special functions of double that .NET does not have: the complementary error function for the exact GELU
    /// and eˣ − 1 for ELU, ln(1 + x) for the losses
    /// </summary>
    internal static class SpecialFunctions
    {
        /// <summary>
        /// 1 / √π
        /// </summary>
        private const double InverseSqrtPi = 0.56418958354775628695;

        /// <summary>
        /// erfc(x) is below the smallest positive double after this argument
        /// </summary>
        private const double ErfcUnderflow = 26.543;

        // The rational approximations of W. J. Cody, "Rational Chebyshev approximations for the error function",
        // Mathematics of Computation 23 (1969), as in his routine CALERF (SPECFUN, Netlib). The relative error
        // is about 1e-16 in each interval
        private static readonly double[] SmallNumerator = { 3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02, 3.20937758913846947e03, 1.85777706184603153e-1 };
        private static readonly double[] SmallDenominator = { 2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03, 2.84423683343917062e03 };
        private static readonly double[] MiddleNumerator =
        {
            5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01, 2.98635138197400131e02, 8.81952221241769090e02,
            1.71204761263407058e03, 2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8,
        };

        private static readonly double[] MiddleDenominator =
        {
            1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02, 1.62138957456669019e03, 3.29079923573345963e03,
            4.36261909014324716e03, 3.43936767414372164e03, 1.23033935480374942e03,
        };

        private static readonly double[] LargeNumerator = { 3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1, 1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2 };
        private static readonly double[] LargeDenominator = { 2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1, 6.05183413124413191e-2, 2.33520497626869185e-3 };

        /// <summary>
        /// The complementary error function erfc(x) = 1 − erf(x) = 2/√π ∫ₓ^∞ e^(−t²) dt, with a small relative error
        /// for every x: also in the tail, where 1 − erf(x) would lose all digits. NaN gives NaN
        /// </summary>
        public static double Erfc(double x)
        {
            double y = Math.Abs(x);
            double result;
            if (y <= 0.46875)
            {
                // erf(x) = x·P(x²)/Q(x²) near zero
                double ysq = y * y;
                double numerator = SmallNumerator[4] * ysq;
                double denominator = ysq;
                for (int i = 0; i < 3; i++)
                {
                    numerator = (numerator + SmallNumerator[i]) * ysq;
                    denominator = (denominator + SmallDenominator[i]) * ysq;
                }

                return 1 - x * (numerator + SmallNumerator[3]) / (denominator + SmallDenominator[3]);
            }

            if (y <= 4)
            {
                double numerator = MiddleNumerator[8] * y;
                double denominator = y;
                for (int i = 0; i < 7; i++)
                {
                    numerator = (numerator + MiddleNumerator[i]) * y;
                    denominator = (denominator + MiddleDenominator[i]) * y;
                }

                result = (numerator + MiddleNumerator[7]) / (denominator + MiddleDenominator[7]) * ExpMinusSquare(y);
            }
            else if (y < ErfcUnderflow)
            {
                double inverseSquare = 1 / (y * y);
                double numerator = LargeNumerator[5] * inverseSquare;
                double denominator = inverseSquare;
                for (int i = 0; i < 4; i++)
                {
                    numerator = (numerator + LargeNumerator[i]) * inverseSquare;
                    denominator = (denominator + LargeDenominator[i]) * inverseSquare;
                }

                result = inverseSquare * (numerator + LargeNumerator[4]) / (denominator + LargeDenominator[4]);
                result = (InverseSqrtPi - result) / y * ExpMinusSquare(y);
            }
            else if (y >= ErfcUnderflow)
            {
                result = 0;
            }
            else
            {
                return double.NaN;
            }

            return x < 0 ? 2 - result : result;
        }

        /// <summary>
        /// eˣ − 1 with a small relative error for every x, also near zero, where Math.Exp(x) − 1 loses the digits
        /// (.NET has no expm1). The method of W. Kahan: with u = eˣ rounded, (u − 1)·(x / ln u). The rounding error
        /// of u cancels in the ratio, so the result keeps the relative accuracy of double. NaN gives NaN
        /// </summary>
        public static double ExpMinusOne(double x)
        {
            double u = Math.Exp(x);
            if (u == 1)
            {
                // |x| is below half the step of double at 1: eˣ − 1 = x in double; ±0 keeps its sign
                return x;
            }

            double uMinusOne = u - 1;
            if (uMinusOne == -1 || double.IsPositiveInfinity(u))
            {
                // eˣ underflows or overflows: the limits −1 and +∞, where ln u would give ∞/∞
                return uMinusOne;
            }

            // x / ln u first: the product (u − 1)·x overflows for eˣ near double.MaxValue
            return uMinusOne * (x / Math.Log(u));
        }

        /// <summary>
        /// ln(1 + x) with a small relative error for every x &gt; −1, also near zero, where Math.Log(1 + x) loses
        /// the digits (.NET has no log1p). The method of W. Kahan: with u = 1 + x rounded, ln u · (x / (u − 1)).
        /// x = −1 gives −∞, x &lt; −1 and NaN give NaN
        /// </summary>
        public static double LogOnePlus(double x)
        {
            double u = 1 + x;
            if (u == 1)
            {
                // |x| is below half the step of double at 1: ln(1 + x) = x in double; ±0 keeps its sign
                return x;
            }

            if (double.IsPositiveInfinity(x))
            {
                // x / (u − 1) would be ∞/∞
                return x;
            }

            // x / (u − 1) first: the product ln u · x overflows for x near double.MaxValue
            return Math.Log(u) * (x / (u - 1));
        }

        /// <summary>
        /// e^(−y²) without the rounding error of y² in the exponent: y² is split into an exact square and a small rest,
        /// as in CALERF
        /// </summary>
        private static double ExpMinusSquare(double y)
        {
            double head = Math.Floor(y * 16) / 16;
            double rest = (y - head) * (y + head);
            return Math.Exp(-head * head) * Math.Exp(-rest);
        }
    }
}
