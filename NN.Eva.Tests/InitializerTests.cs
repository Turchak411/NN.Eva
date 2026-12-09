using System;
using System.Linq;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The variance of the values agrees with the formula of each initializer. 60000 values: the relative standard deviation
    /// of the sample variance is about 0.4% for the uniform and 0.6% for the normal distribution, the tolerance is 3%
    /// </summary>
    public class InitializerTests
    {
        private const int FanIn = 300;
        private const int FanOut = 200;

        private static readonly object[] ScaledCases =
        {
            new object[] { Initializer.XavierUniform, 2.0 / (FanIn + FanOut), true },
            new object[] { Initializer.XavierNormal, 2.0 / (FanIn + FanOut), false },
            new object[] { Initializer.HeUniform, 2.0 / FanIn, true },
            new object[] { Initializer.HeNormal, 2.0 / FanIn, false }
        };

        [TestCaseSource(nameof(ScaledCases))]
        public void Scaled_VarianceOfFormula(Initializer initializer, double variance, bool uniform)
        {
            float[] values = Initialize(initializer, seed: 1);

            Assert.That(Mean(values), Is.EqualTo(0).Within(5 * Math.Sqrt(variance / values.Length)));
            Assert.That(Variance(values), Is.EqualTo(variance).Within(0.03 * variance));
            if (uniform)
            {
                // U(-l, l) with l² / 3 = variance
                double limit = Math.Sqrt(3 * variance);
                Assert.That(values.Max(v => Math.Abs((double)v)), Is.LessThanOrEqualTo(limit).And.GreaterThan(0.99 * limit));
            }
            else
            {
                // A normal distribution has values beyond 3σ: about 0.27%
                Assert.That(values.Count(v => Math.Abs(v) > 3 * Math.Sqrt(variance)) / (double)values.Length, Is.EqualTo(0.0027).Within(0.001));
            }
        }

        [Test]
        public void Uniform_VarianceAndBounds()
        {
            float[] values = Initialize(Initializer.Uniform(-0.5f, 1.5f), seed: 2);

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(-0.5f));
            Assert.That(values.Max(), Is.LessThan(1.5f));
            Assert.That(Mean(values), Is.EqualTo(0.5).Within(0.01));
            Assert.That(Variance(values), Is.EqualTo(4.0 / 12).Within(0.03 * 4 / 12));
        }

        [Test]
        public void Normal_MeanAndVariance()
        {
            float[] values = Initialize(Initializer.Normal(0.1f, 0.02f), seed: 3);

            Assert.That(Mean(values), Is.EqualTo(0.1).Within(0.0005));
            Assert.That(Variance(values), Is.EqualTo(0.0004).Within(0.03 * 0.0004));
        }

        [Test]
        public void ZerosAndConstant_OverwriteValues()
        {
            var tensor = new Tensor(new Shape(3, 4));
            var random = new RandomGenerator(4);
            tensor.Fill(7);

            Initializer.Zeros.Initialize(tensor, 3, 4, random);
            Assert.That(tensor.ToArray(), Is.All.Zero);

            Initializer.Constant(0.25f).Initialize(tensor, 3, 4, random);
            Assert.That(tensor.ToArray(), Is.All.EqualTo(0.25f));
        }

        [Test]
        public void ZerosAndConstant_DoNotUseRandom()
        {
            var used = new RandomGenerator(5);
            var unused = new RandomGenerator(5);

            Initializer.Zeros.Initialize(new Tensor(new Shape(10)), 10, 1, used);
            Initializer.Constant(1).Initialize(new Tensor(new Shape(10)), 10, 1, used);

            Assert.That(used.NextUInt64(), Is.EqualTo(unused.NextUInt64()));
        }

        [Test]
        public void SameSeed_SameValues_OtherSeed_OtherValues()
        {
            foreach (Initializer initializer in new[] { Initializer.XavierUniform, Initializer.HeNormal, Initializer.Uniform(-1, 1), Initializer.Normal(0, 1) })
            {
                float[] first = Initialize(initializer, seed: 6);
                float[] second = Initialize(initializer, seed: 6);
                float[] other = Initialize(initializer, seed: 7);

                Assert.That(second, Is.EqualTo(first), initializer.ToString());
                Assert.That(other, Is.Not.EqualTo(first), initializer.ToString());
            }
        }

        [Test]
        public void Initialize_View_ChangesOnlyItsPart()
        {
            var tensor = new Tensor(new Shape(4, 3));
            tensor.Fill(9);

            Initializer.HeUniform.Initialize(tensor.Slice(1, 2), 3, 3, new RandomGenerator(8));

            Assert.That(tensor.Slice(0, 1).ToArray(), Is.All.EqualTo(9f));
            Assert.That(tensor.Slice(3, 1).ToArray(), Is.All.EqualTo(9f));
            Assert.That(tensor.Slice(1, 2).ToArray(), Has.None.EqualTo(9f));
        }

        [Test]
        public void Initialize_SameAsRandomGenerator()
        {
            // The scale is √(6 / (fanIn + fanOut)) as float: the values are those of FillUniform with it
            var tensor = new Tensor(new Shape(5, 3));
            Initializer.XavierUniform.Initialize(tensor, 5, 3, new RandomGenerator(9));

            var expected = new float[15];
            float limit = (float)Math.Sqrt(6.0 / 8);
            new RandomGenerator(9).FillUniform(expected, -limit, limit);

            Assert.That(tensor.ToArray(), Is.EqualTo(expected));
        }

        [Test]
        public void ToString_Names()
        {
            Assert.That(Initializer.Zeros.ToString(), Is.EqualTo("Zeros"));
            Assert.That(Initializer.Constant(0.5f).ToString(), Is.EqualTo("Constant(0.5)"));
            Assert.That(Initializer.Uniform(-0.1f, 0.1f).ToString(), Is.EqualTo("Uniform(-0.1, 0.1)"));
            Assert.That(Initializer.Normal(0, 0.02f).ToString(), Is.EqualTo("Normal(0, 0.02)"));
            Assert.That(Initializer.XavierUniform.ToString(), Is.EqualTo("XavierUniform"));
            Assert.That(Initializer.XavierNormal.ToString(), Is.EqualTo("XavierNormal"));
            Assert.That(Initializer.HeUniform.ToString(), Is.EqualTo("HeUniform"));
            Assert.That(Initializer.HeNormal.ToString(), Is.EqualTo("HeNormal"));
        }

        [Test]
        public void ArgumentErrors_NameTheParameter()
        {
            var tensor = new Tensor(new Shape(2));
            var random = new RandomGenerator(10);

            Assert.That(Assert.Throws<ArgumentNullException>(() => Initializer.HeNormal.Initialize(null!, 1, 1, random))!.ParamName, Is.EqualTo("value"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => Initializer.HeNormal.Initialize(tensor, 1, 1, null!))!.ParamName, Is.EqualTo("random"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Zeros.Initialize(tensor, 0, 1, random))!.ParamName, Is.EqualTo("fanIn"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Zeros.Initialize(tensor, 1, -1, random))!.ParamName, Is.EqualTo("fanOut"));

            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Constant(float.NaN))!.ParamName, Is.EqualTo("value"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Uniform(float.NegativeInfinity, 1))!.ParamName, Is.EqualTo("minInclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Uniform(float.NaN, 1))!.ParamName, Is.EqualTo("minInclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Constant(float.PositiveInfinity))!.ParamName, Is.EqualTo("value"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Uniform(1, 1))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Uniform(0, float.NaN))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Normal(float.NaN, 1))!.ParamName, Is.EqualTo("mean"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Normal(0, -1))!.ParamName, Is.EqualTo("standardDeviation"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Initializer.Normal(0, float.PositiveInfinity))!.ParamName, Is.EqualTo("standardDeviation"));
        }

        [Test]
        public void Scaled_LargestFans_FiniteValues()
        {
            float[] values = new float[100];
            var tensor = new Tensor(new Shape(100));

            Initializer.XavierNormal.Initialize(tensor, int.MaxValue, int.MaxValue, new RandomGenerator(11));
            tensor.Data.CopyTo(values);

            Assert.That(values.All(v => !float.IsNaN(v) && !float.IsInfinity(v)), Is.True);
            Assert.That(values.Any(v => v != 0), Is.True);
        }

#if NET
        [Test]
        public void Initialize_AllocatesNothing()
        {
            var tensor = new Tensor(new Shape(64, 32));
            var random = new RandomGenerator(12);
            Initializer[] initializers = { Initializer.Zeros, Initializer.XavierUniform, Initializer.XavierNormal, Initializer.HeUniform, Initializer.HeNormal };
            foreach (Initializer initializer in initializers)
            {
                initializer.Initialize(tensor, 64, 32, random);   // the methods are compiled before the measurement
            }

            long before = GC.GetAllocatedBytesForCurrentThread();
            foreach (Initializer initializer in initializers)
            {
                initializer.Initialize(tensor, 64, 32, random);
            }

            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }
#endif

        private static float[] Initialize(Initializer initializer, long seed)
        {
            var tensor = new Tensor(new Shape(FanIn, FanOut));
            initializer.Initialize(tensor, FanIn, FanOut, new RandomGenerator(seed));
            return tensor.ToArray();
        }

        private static double Mean(float[] values)
        {
            return values.Average(v => (double)v);
        }

        private static double Variance(float[] values)
        {
            double mean = Mean(values);
            return values.Sum(v => (v - mean) * (v - mean)) / values.Length;
        }
    }
}
