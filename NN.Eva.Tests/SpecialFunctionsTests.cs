using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The reference values of erfc are computed by the Taylor series of erf with 800 decimal digits (BigInteger)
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
