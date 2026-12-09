using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// Erfc and ExpMinusOne. The reference values of erfc are computed by the Taylor series of erf with 800 decimal digits (BigInteger)
    /// and rounded to double. Over [−27, 27] the largest relative error of <see cref="SpecialFunctions.Erfc"/>
    /// against that series was 4.6e-16
    /// </summary>
    public class SpecialFunctionsTests
    {
        // Each interval of the approximation of Cody, its bounds 0.46875 and 4, the negative arguments and the tail
        [TestCase(0.0, 1.0)]
        [TestCase(0.25, 0.7236736098317631)]
        [TestCase(0.46875, 0.507386526782062)]
        [TestCase(0.5, 0.4795001221869535)]
        [TestCase(1.0, 0.15729920705028513)]
        [TestCase(2.0, 0.004677734981047266)]
        [TestCase(4.0, 1.541725790028002E-08)]
        [TestCase(4.5, 1.9661604415428876E-10)]
        [TestCase(10.0, 2.088487583762545E-45)]
        [TestCase(26.5, 2.2109076642637343E-307)]
        [TestCase(-0.25, 1.276326390168237)]
        [TestCase(-1.0, 1.8427007929497148)]
        [TestCase(-3.0, 1.9999779095030015)]
        public void Erfc_ReferenceValues(double x, double expected)
        {
            Assert.That(SpecialFunctions.Erfc(x), Is.EqualTo(expected).Within(2e-15 * expected));
        }

        [Test]
        public void Erfc_Limits()
        {
            Assert.That(SpecialFunctions.Erfc(27), Is.Zero);
            Assert.That(SpecialFunctions.Erfc(-27), Is.EqualTo(2));
            Assert.That(SpecialFunctions.Erfc(double.PositiveInfinity), Is.Zero);
            Assert.That(SpecialFunctions.Erfc(double.NegativeInfinity), Is.EqualTo(2));
            Assert.That(SpecialFunctions.Erfc(double.NaN), Is.NaN);
        }

        // e − 1, 1/e − 1, √e − 1 and e¹⁰ − 1 rounded to double
        [TestCase(1.0, 1.718281828459045)]
        [TestCase(-1.0, -0.6321205588285577)]
        [TestCase(0.5, 0.6487212707001282)]
        [TestCase(10.0, 22025.465794806718)]
        public void ExpMinusOne_ReferenceValues(double x, double expected)
        {
            Assert.That(SpecialFunctions.ExpMinusOne(x), Is.EqualTo(expected).Within(2e-15 * Math.Abs(expected)));
        }

        [Test]
        public void ExpMinusOne_NearZero_KeepsRelativeAccuracy()
        {
            // Math.Exp(x) − 1 has the relative error 1e-16 / |x| here; the series x + x²/2 + … is exact to double
            foreach (double magnitude in new[] { 1e-3, 1e-5, 1e-8, 1e-10, 1e-12, 1e-15, 6e-17, 1e-17, 1e-20, 1e-300 })
            {
                foreach (double x in new[] { magnitude, -magnitude })
                {
                    double series = x * (1 + x / 2 * (1 + x / 3 * (1 + x / 4 * (1 + x / 5 * (1 + x / 6)))));
                    Assert.That(SpecialFunctions.ExpMinusOne(x), Is.EqualTo(series).Within(2e-15 * Math.Abs(series)), $"x = {x}");
                }
            }
        }

        [Test]
        public void ExpMinusOne_LargeArgument_NoOverflowOfTheProduct()
        {
            // (u − 1)·x would overflow before the division by ln u: e⁷⁰⁹ ≈ 8.2·10³⁰⁷
            Assert.That(SpecialFunctions.ExpMinusOne(709), Is.EqualTo(Math.Exp(709)).Within(2e-15 * Math.Exp(709)));
        }

        // ln 2, ln 0.5, ln 1.5 and ln(10¹⁰ + 1) rounded to double
        [TestCase(1.0, 0.6931471805599453)]
        [TestCase(-0.5, -0.6931471805599453)]
        [TestCase(0.5, 0.4054651081081644)]
        [TestCase(1e10, 23.025850930040455)]
        public void LogOnePlus_ReferenceValues(double x, double expected)
        {
            Assert.That(SpecialFunctions.LogOnePlus(x), Is.EqualTo(expected).Within(2e-15 * Math.Abs(expected)));
        }

        [Test]
        public void LogOnePlus_NearZero_KeepsRelativeAccuracy()
        {
            // Math.Log(1 + x) has the relative error 1e-16 / |x| here; the series x − x²/2 + … is exact to double
            foreach (double magnitude in new[] { 1e-3, 1e-5, 1e-8, 1e-10, 1e-12, 1e-15, 6e-17, 1e-17, 1e-20, 1e-300 })
            {
                foreach (double x in new[] { magnitude, -magnitude })
                {
                    double series = x * (1 - x * (1.0 / 2 - x * (1.0 / 3 - x * (1.0 / 4 - x * (1.0 / 5 - x / 6)))));
                    Assert.That(SpecialFunctions.LogOnePlus(x), Is.EqualTo(series).Within(2e-15 * Math.Abs(series)), $"x = {x}");
                }
            }
        }

        [Test]
        public void LogOnePlus_Limits()
        {
            Assert.That(BitConverter.GetBytes(SpecialFunctions.LogOnePlus(-0.0)), Is.EqualTo(BitConverter.GetBytes(-0.0)));
            Assert.That(SpecialFunctions.LogOnePlus(-1), Is.EqualTo(double.NegativeInfinity));
            Assert.That(SpecialFunctions.LogOnePlus(-2), Is.NaN);
            Assert.That(SpecialFunctions.LogOnePlus(double.MaxValue), Is.EqualTo(Math.Log(double.MaxValue)).Within(1e-13));
            Assert.That(SpecialFunctions.LogOnePlus(double.PositiveInfinity), Is.EqualTo(double.PositiveInfinity));
            Assert.That(SpecialFunctions.LogOnePlus(double.NaN), Is.NaN);
        }

        [Test]
        public void ExpMinusOne_Limits()
        {
            Assert.That(BitConverter.GetBytes(SpecialFunctions.ExpMinusOne(-0.0)), Is.EqualTo(BitConverter.GetBytes(-0.0)));
            Assert.That(SpecialFunctions.ExpMinusOne(0.0), Is.Zero);
            Assert.That(SpecialFunctions.ExpMinusOne(-50), Is.EqualTo(-1));
            Assert.That(SpecialFunctions.ExpMinusOne(-800), Is.EqualTo(-1));
            Assert.That(SpecialFunctions.ExpMinusOne(double.NegativeInfinity), Is.EqualTo(-1));
            Assert.That(SpecialFunctions.ExpMinusOne(710), Is.EqualTo(double.PositiveInfinity));
            Assert.That(SpecialFunctions.ExpMinusOne(double.PositiveInfinity), Is.EqualTo(double.PositiveInfinity));
            Assert.That(SpecialFunctions.ExpMinusOne(double.NaN), Is.NaN);
        }

        [Test]
        public void Erfc_SymmetricAndDecreasing()
        {
            double previous = 2;
            for (double x = -6; x <= 6; x += 0.01)
            {
                double value = SpecialFunctions.Erfc(x);
                Assert.That(value + SpecialFunctions.Erfc(-x), Is.EqualTo(2).Within(1e-15), $"x = {x}");
                Assert.That(value, Is.LessThanOrEqualTo(previous), $"x = {x}");
                previous = value;
            }
        }
    }
}
