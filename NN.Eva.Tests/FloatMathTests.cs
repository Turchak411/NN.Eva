using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The functions of float agree with the functions of double rounded to float. On netstandard2.0 they are exactly
    /// these rounded functions, on net10.0 MathF may differ from them in the last bit
    /// </summary>
    public class FloatMathTests
    {
        [TestCase(-2f)]
        [TestCase(0f)]
        [TestCase(1.5f)]
        public void Exp_AsDouble(float x)
        {
            Assert.That(FloatMath.Exp(x), Is.EqualTo((float)Math.Exp(x)).Within(1).Ulps);
        }

        [TestCase(0.5f)]
        [TestCase(1f)]
        [TestCase(10f)]
        public void Log_AsDouble(float x)
        {
            Assert.That(FloatMath.Log(x), Is.EqualTo((float)Math.Log(x)).Within(1).Ulps);
        }

        [TestCase(-3f)]
        [TestCase(0.5f)]
        public void Tanh_AsDouble(float x)
        {
            Assert.That(FloatMath.Tanh(x), Is.EqualTo((float)Math.Tanh(x)).Within(1).Ulps);
        }

        [Test]
        public void OtherFunctions_AsDouble()
        {
            Assert.That(FloatMath.Sqrt(2f), Is.EqualTo((float)Math.Sqrt(2)).Within(1).Ulps);
            Assert.That(FloatMath.Pow(2f, 0.5f), Is.EqualTo((float)Math.Pow(2, 0.5)).Within(1).Ulps);
            Assert.That(FloatMath.Sin(1f), Is.EqualTo((float)Math.Sin(1)).Within(1).Ulps);
            Assert.That(FloatMath.Cos(1f), Is.EqualTo((float)Math.Cos(1)).Within(1).Ulps);
        }
    }
}
