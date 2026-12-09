using System;
using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The recorded values were computed by an independent implementation on BigInteger. The values of the reference state
    /// (1, 2, 3, 4) of xoshiro256** and of SplitMix64 from 1234567 are those of the reference implementations of the authors.
    /// They are the same on every platform: net10.0, netstandard2.0 on .NET 10 and on .NET Framework 4.8
    /// </summary>
    public class RandomGeneratorTests
    {
        private const int SampleCount = 100_000;

        [Test]
        public void NextUInt64_ReferenceState_ValuesOfReferenceImplementation()
        {
            var random = new RandomGenerator(1, 2, 3, 4);

            ulong[] values = Enumerable.Range(0, 6).Select(_ => random.NextUInt64()).ToArray();

            Assert.That(values, Is.EqualTo(new ulong[] { 11520, 0, 1509978240, 1215971899390074240, 1216172134540287360, 607988272756665600 }));
        }

        [Test]
        public void SplitMix64_ValuesOfReferenceImplementation()
        {
            ulong state = 1234567;

            ulong[] values = Enumerable.Range(0, 5).Select(_ => RandomGenerator.SplitMix64(ref state)).ToArray();

            Assert.That(values, Is.EqualTo(new ulong[]
            {
                6457827717110365317, 3203168211198807973, 9817491932198370423, 4593380528125082431, 16408922859458223821
            }));
        }

        [Test]
        public void Constructor_ZeroState_Throws()
        {
            Assert.Throws<ArgumentException>(() => _ = new RandomGenerator(0, 0, 0, 0));
        }

        [Test]
        public void NextUInt64_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            ulong[] values = Enumerable.Range(0, 4).Select(_ => random.NextUInt64()).ToArray();

            Assert.That(values, Is.EqualTo(new ulong[] { 1546998764402558742, 6990951692964543102, 12544586762248559009, 17057574109182124193 }));
        }

        [Test]
        public void NextFloat_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            float[] values = Enumerable.Range(0, 4).Select(_ => random.NextFloat()).ToArray();

            Assert.That(values, Is.EqualTo(new[] { 0.08386296f, 0.378980219f, 0.6800434f, 0.9246929f }));
        }

        [Test]
        public void NextInt_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            int[] values = Enumerable.Range(0, 6).Select(_ => random.NextInt(10)).ToArray();

            Assert.That(values, Is.EqualTo(new[] { 0, 3, 6, 9, 9, 7 }));
        }

        [Test]
        public void NextInt_RangeWithRejection_Seed42_RecordedValues()
        {
            // One of the draws is rejected and made again: without the rejection the values differ
            var random = new RandomGenerator(42);

            int[] values = Enumerable.Range(0, 8).Select(_ => random.NextInt(3 << 29)).ToArray();

            Assert.That(values, Is.EqualTo(new[]
            {
                135070769, 610390418, 1095286578, 1489322234, 1597412015, 1239752178, 1158447025, 1226279274
            }));
        }

        [Test]
        public void NextInt_WithLowerBound_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            int[] values = Enumerable.Range(0, 8).Select(_ => random.NextInt(-3, 3)).ToArray();

            Assert.That(values, Is.EqualTo(new[] { -3, -1, 1, 2, 2, 1, 1, 2 }));
        }

        [Test]
        public void NextFloat_InRange_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            float[] values = Enumerable.Range(0, 5).Select(_ => random.NextFloat(-2, 6)).ToArray();

            Assert.That(values, Is.EqualTo(new[] { -1.32909632f, 1.03184175f, 3.44034719f, 5.39754343f, 5.934431f }));
        }

        [Test]
        public void Shuffle_Seed42_RecordedOrder()
        {
            int[] values = Enumerable.Range(0, 10).ToArray();

            new RandomGenerator(42).Shuffle<int>(values);

            Assert.That(values, Is.EqualTo(new[] { 9, 1, 4, 2, 8, 7, 6, 5, 3, 0 }));
        }

        [Test]
        public void DerivedStream_Seed42Key7_RecordedValues()
        {
            var random = new RandomGenerator(RandomGenerator.DeriveSeed(42, 7));

            ulong[] values = Enumerable.Range(0, 3).Select(_ => random.NextUInt64()).ToArray();

            Assert.That(values, Is.EqualTo(new ulong[] { 7859036215306921267, 8251509446239955188, 7611390015706553620 }));
        }

        [Test]
        public void NextNormal_Seed42_RecordedValues()
        {
            var random = new RandomGenerator(42);

            float[] values = Enumerable.Range(0, 4).Select(_ => random.NextNormal()).ToArray();

            Assert.That(values, Is.EqualTo(new[] { -0.7262191f, -0.211196914f, 0.2216227f, 0.5227717f }));
        }

        // The bits of double: the values rounded to float are the same with Math.Log too, so they can't show that
        // the normal numbers are the same on every runtime. The recorded bits were computed by an independent implementation
        // in PowerShell on .NET Framework. Marked: the bits of Math.Log differ there, so the test tells the two apart

        [TestCase(0.5, 0xBFE62E42FEFA39EFUL)]
        [TestCase(0.75, 0xBFD269621134DB92UL)]
        [TestCase(0.1, 0xC0026BB1BBB55515UL)]
        [TestCase(0.3, 0xBFF34378FCBDA720UL)]                       // Math.Log differs
        [TestCase(1e-30, 0xC05144F69FF9FFC4UL)]
        [TestCase(0.9999999999999999, 0xBCA0000000000000UL)]
        [TestCase(4.9303806576313238e-32, 0xC05205966F2B4F12UL)]    // 2^-104, the least argument of the polar method
        [TestCase(0.7071067811865476, 0xBFD62E42FEFA39EDUL)]        // Math.Log differs
        [TestCase(0.123456789, 0xC000BC233ADD5D72UL)]
        [TestCase(0.999, 0xBF5064670D979B73UL)]
        public void DeterministicLog_RecordedBits(double x, ulong bits)
        {
            Assert.That(Bits(RandomGenerator.DeterministicLog(x)), Is.EqualTo(bits));
        }

        [Test]
        public void NextStandardNormal_Seed42_RecordedBits()
        {
            var random = new RandomGenerator(42);

            ulong[] values = Enumerable.Range(0, 6).Select(_ => Bits(random.NextStandardNormal())).ToArray();

            Assert.That(values, Is.EqualTo(new[]
            {
                0xBFE73D2FEB0FB377UL, 0xBFCB088028693F9CUL,
                0x3FCC5E21F7812A4EUL,                         // Math.Log differs
                0x3FE0BA8BB0C5FA51UL, 0x3FDDB514BFAC5B4EUL, 0x3FE7B6195D5A3E23UL
            }));
        }

        [Test]
        public void NextStandardNormal_HashOfBits_SameOnEveryRuntime()
        {
            // FNV-1a over the bits of 100000 numbers: the whole path of the normal distribution with the arguments
            // of the logarithm as they come. Recorded on .NET 10 x64; the same on .NET Framework 4.8 x64 and x86
            var random = new RandomGenerator(42);
            ulong hash = 14695981039346656037;
            for (int i = 0; i < SampleCount; i++)
            {
                hash = unchecked((hash ^ Bits(random.NextStandardNormal())) * 1099511628211);
            }

            Assert.That(hash, Is.EqualTo(0x8563394920623500UL));
        }

        [Test]
        public void SameSeed_SameSequence_OtherSeed_OtherSequence()
        {
            var first = new RandomGenerator(7);
            var second = new RandomGenerator(7);
            var other = new RandomGenerator(8);

            ulong[] a = Enumerable.Range(0, 100).Select(_ => first.NextUInt64()).ToArray();
            ulong[] b = Enumerable.Range(0, 100).Select(_ => second.NextUInt64()).ToArray();
            ulong[] c = Enumerable.Range(0, 100).Select(_ => other.NextUInt64()).ToArray();

            Assert.That(b, Is.EqualTo(a));
            Assert.That(c.Intersect(a), Is.Empty);
        }

        [Test]
        public void NextFloat_UniformInUnitInterval()
        {
            var random = new RandomGenerator(1);
            var values = new double[SampleCount];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = random.NextFloat();
            }

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(0.0));
            Assert.That(values.Max(), Is.LessThan(1.0));
            Assert.That(Mean(values), Is.EqualTo(0.5).Within(0.005));
            Assert.That(Variance(values), Is.EqualTo(1.0 / 12).Within(0.002));
        }

        [Test]
        public void NextDouble_UniformInUnitInterval()
        {
            var random = new RandomGenerator(2);
            double[] values = Enumerable.Range(0, SampleCount).Select(_ => random.NextDouble()).ToArray();

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(0.0));
            Assert.That(values.Max(), Is.LessThan(1.0));
            Assert.That(Mean(values), Is.EqualTo(0.5).Within(0.005));
            Assert.That(Variance(values), Is.EqualTo(1.0 / 12).Within(0.002));
        }

        [Test]
        public void FillUniform_InRange_SameAsNextFloat()
        {
            var random = new RandomGenerator(3);
            var values = new float[SampleCount];

            random.FillUniform(values, -2, 6);

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(-2f));
            Assert.That(values.Max(), Is.LessThan(6f));
            double[] asDouble = values.Select(v => (double)v).ToArray();
            Assert.That(Mean(asDouble), Is.EqualTo(2).Within(0.04));
            Assert.That(Variance(asDouble), Is.EqualTo(64.0 / 12).Within(0.15));

            var calls = new RandomGenerator(3);
            Assert.That(Enumerable.Range(0, 100).Select(_ => calls.NextFloat(-2, 6)), Is.EqualTo(values.Take(100)));
        }

        [Test]
        public void NextFloat_AdjacentBounds_ReturnsLowerBound()
        {
            // Between 1 and the next float there is nothing: every number of the range is rounded down to 1
            var random = new RandomGenerator(4);
            const float next = 1.00000012f;

            float[] values = Enumerable.Range(0, 1000).Select(_ => random.NextFloat(1, next)).ToArray();

            Assert.That(values, Is.All.EqualTo(1f));
        }

        [Test]
        public void NextFloat_FourFloatsRange_LowerBoundAsOftenAsOthers()
        {
            // [1, 1 + 4 steps): rounded to the nearest float, 1 would get half of its share, 12.5% instead of 25%
            const float step = 1f / (1 << 23);
            var random = new RandomGenerator(21);
            var counts = new int[4];
            for (int i = 0; i < SampleCount; i++)
            {
                counts[(int)Math.Round((random.NextFloat(1, 1 + 4 * step) - 1) / step)]++;
            }

            // 25000 each, standard deviation ≈ 137
            Assert.That(counts, Is.All.InRange(24300, 25700));
        }

        [TestCase(-1f, 0f)]
        [TestCase(-3e-45f, 3e-45f)]
        public void NextFloat_RangeAroundZero_NoNegativeZeroAndBelowUpperBound(float min, float max)
        {
            var random = new RandomGenerator(22);

            float[] values = Enumerable.Range(0, 10_000).Select(_ => random.NextFloat(min, max)).ToArray();

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(min));
            Assert.That(values.Max(), Is.LessThan(max));
            Assert.That(values.Count(v => v == 0 && Bits(v) >> 63 == 1), Is.Zero);   // the sign bit of -0
        }

        [Test]
        public void NextFloat_InRange_ConsumesOneOutput()
        {
            var ranged = new RandomGenerator(23);
            var raw = new RandomGenerator(23);
            for (int i = 0; i < 1000; i++)
            {
                ranged.NextFloat(1, 1.00000012f);
                raw.NextUInt64();
            }

            Assert.That(ranged.NextUInt64(), Is.EqualTo(raw.NextUInt64()));
        }

        [Test]
        public void NextNormal_NearFloatLimit_MayBeInfinite()
        {
            var random = new RandomGenerator(24);

            float[] values = Enumerable.Range(0, 100).Select(_ => random.NextNormal(0, float.MaxValue)).ToArray();

            Assert.That(values.Count(float.IsInfinity), Is.Positive);
        }

        [Test]
        public void NextFloat_WidestRange_FiniteAndBelowUpperBound()
        {
            var random = new RandomGenerator(5);

            float[] values = Enumerable.Range(0, 1000).Select(_ => random.NextFloat(float.MinValue, float.MaxValue)).ToArray();

            Assert.That(values.Min(), Is.GreaterThanOrEqualTo(float.MinValue));
            Assert.That(values.Max(), Is.LessThan(float.MaxValue));
        }

        [Test]
        public void NextNormal_StandardMoments()
        {
            var random = new RandomGenerator(6);
            double[] values = Enumerable.Range(0, SampleCount).Select(_ => (double)random.NextNormal()).ToArray();

            Assert.That(Mean(values), Is.EqualTo(0).Within(0.02));
            Assert.That(Variance(values), Is.EqualTo(1).Within(0.03));
            // The share within one and within two standard deviations: 68.27% and 95.45%
            Assert.That(values.Count(v => Math.Abs(v) < 1) / (double)SampleCount, Is.EqualTo(0.6827).Within(0.01));
            Assert.That(values.Count(v => Math.Abs(v) < 2) / (double)SampleCount, Is.EqualTo(0.9545).Within(0.005));
        }

        [Test]
        public void FillNormal_MeanAndDeviation_SameAsNextNormal()
        {
            var random = new RandomGenerator(7);
            var values = new float[SampleCount];

            random.FillNormal(values, 3, 2);

            double[] asDouble = values.Select(v => (double)v).ToArray();
            Assert.That(Mean(asDouble), Is.EqualTo(3).Within(0.04));
            Assert.That(Math.Sqrt(Variance(asDouble)), Is.EqualTo(2).Within(0.03));

            var calls = new RandomGenerator(7);
            Assert.That(Enumerable.Range(0, 101).Select(_ => calls.NextNormal(3, 2)), Is.EqualTo(values.Take(101)));
        }

        [Test]
        public void NextNormal_ZeroDeviation_ReturnsMean()
        {
            var random = new RandomGenerator(8);

            Assert.That(random.NextNormal(1.5f, 0), Is.EqualTo(1.5f));
            Assert.That(random.NextNormal(1.5f, 0), Is.EqualTo(1.5f));
        }

        [Test]
        public void NextInt_EveryValueEquallyOften()
        {
            var random = new RandomGenerator(9);
            var counts = new int[10];
            for (int i = 0; i < SampleCount; i++)
            {
                counts[random.NextInt(10)]++;
            }

            // 10000 each, standard deviation ≈ 95
            Assert.That(counts, Is.All.InRange(9500, 10500));
        }

        [Test]
        public void NextInt_RangeWithFrequentRejection_Uniform()
        {
            // 2^32 mod range = 2^30: a quarter of the outputs is drawn again
            const int range = 3 << 29;
            var random = new RandomGenerator(10);
            var remainders = new int[3];
            int outside = 0;
            for (int i = 0; i < SampleCount; i++)
            {
                int value = random.NextInt(range);
                if (value < 0 || value >= range)
                {
                    outside++;
                    continue;
                }

                remainders[value % 3]++;
            }

            // Without the rejection a value k is made by 2 or 3 of the 8 outputs per three values: 2 if k % 3 == 2.
            // The remainders 0, 1, 2 would get 37.5%, 37.5% and 25%; the thirds of the range would not show it,
            // the bias is spread evenly over the range. With the rejection 33333 each, standard deviation ≈ 149
            Assert.That(outside, Is.Zero);
            Assert.That(remainders, Is.All.InRange(32583, 34083));
        }

        [Test]
        public void NextInt_WithLowerBound_CoversRangeOnly()
        {
            var random = new RandomGenerator(11);

            int[] values = Enumerable.Range(0, 1000).Select(_ => random.NextInt(-3, 3)).ToArray();

            Assert.That(values.Distinct().OrderBy(v => v), Is.EqualTo(new[] { -3, -2, -1, 0, 1, 2 }));
        }

        [Test]
        public void NextInt_WholeIntRange_Works()
        {
            var random = new RandomGenerator(12);

            int[] values = Enumerable.Range(0, 1000).Select(_ => random.NextInt(int.MinValue, int.MaxValue)).ToArray();

            Assert.That(values, Is.All.LessThan(int.MaxValue));
            Assert.That(values.Count(v => v < 0), Is.InRange(400, 600));
            Assert.That(new RandomGenerator(12).NextInt(1), Is.Zero);
        }

        [Test]
        public void Shuffle_Permutation_Reproducible()
        {
            int[] first = Enumerable.Range(0, 50).ToArray();
            int[] second = Enumerable.Range(0, 50).ToArray();

            new RandomGenerator(13).Shuffle<int>(first);
            new RandomGenerator(13).Shuffle<int>(second);

            Assert.That(first, Is.EquivalentTo(Enumerable.Range(0, 50)));
            Assert.That(first, Is.Not.EqualTo(Enumerable.Range(0, 50)));
            Assert.That(second, Is.EqualTo(first));
        }

        [Test]
        public void Shuffle_EveryPositionEquallyLikely()
        {
            var random = new RandomGenerator(14);
            var values = new int[5];
            var positionsOfZero = new int[5];
            for (int i = 0; i < 50_000; i++)
            {
                for (int j = 0; j < values.Length; j++)
                {
                    values[j] = j;
                }

                random.Shuffle<int>(values);
                positionsOfZero[Array.IndexOf(values, 0)]++;
            }

            // 10000 each, standard deviation ≈ 89
            Assert.That(positionsOfZero, Is.All.InRange(9500, 10500));
        }

        [Test]
        public void Shuffle_EmptyAndSingle_Unchanged()
        {
            var random = new RandomGenerator(15);
            int[] single = { 7 };

            random.Shuffle(Span<int>.Empty);
            random.Shuffle<int>(single);

            Assert.That(single, Is.EqualTo(new[] { 7 }));
        }

        [Test]
        public void Reset_SameAsNewGenerator_IncludingPendingNormal()
        {
            var random = new RandomGenerator(16);
            random.NextNormal();   // leaves the second number of the pair

            random.Reset(17);

            var fresh = new RandomGenerator(17);
            Assert.That(random.NextNormal(), Is.EqualTo(fresh.NextNormal()));
            Assert.That(random.NextUInt64(), Is.EqualTo(fresh.NextUInt64()));
        }

        [Test]
        public void DeriveSeed_RecordedValue()
        {
            Assert.That(RandomGenerator.DeriveSeed(42, 7), Is.EqualTo(3603600226484403572));
        }

        [Test]
        public void DeriveSeed_SeveralKeys_SameAsRepeated()
        {
            Assert.That(RandomGenerator.DeriveSeed(42, 3, 5), Is.EqualTo(RandomGenerator.DeriveSeed(RandomGenerator.DeriveSeed(42, 3), 5)));
            Assert.That(RandomGenerator.DeriveSeed(42, 3, 5, 7),
                        Is.EqualTo(RandomGenerator.DeriveSeed(RandomGenerator.DeriveSeed(RandomGenerator.DeriveSeed(42, 3), 5), 7)));
        }

        [Test]
        public void DeriveSeed_DifferentKeysAndSeeds_DifferentSeeds()
        {
            var seeds = new HashSet<long>();
            for (long seed = 0; seed < 30; seed++)
            {
                seeds.Add(seed);
                for (long key = 0; key < 30; key++)
                {
                    seeds.Add(RandomGenerator.DeriveSeed(seed, key));
                    for (long block = 0; block < 4; block++)
                    {
                        seeds.Add(RandomGenerator.DeriveSeed(seed, key, block));
                    }
                }
            }

            // Every seed, every (seed, key) and every (seed, key, block) differ from each other
            Assert.That(seeds, Has.Count.EqualTo(30 + 30 * 30 + 30 * 30 * 4));
            Assert.That(RandomGenerator.DeriveSeed(3, 5), Is.Not.EqualTo(RandomGenerator.DeriveSeed(5, 3)));
        }

        [TestCase(0, 1)]
        [TestCase(7, 8)]
        [TestCase(-1, 0)]
        public void DerivedStreams_NeighbouringKeys_Uncorrelated(long firstKey, long secondKey)
        {
            var first = new RandomGenerator(RandomGenerator.DeriveSeed(42, firstKey));
            var second = new RandomGenerator(RandomGenerator.DeriveSeed(42, secondKey));
            double[] a = Enumerable.Range(0, 10_000).Select(_ => first.NextDouble()).ToArray();
            double[] b = Enumerable.Range(0, 10_000).Select(_ => second.NextDouble()).ToArray();

            // The correlation of independent samples: standard deviation 0.01
            Assert.That(Correlation(a, b), Is.EqualTo(0).Within(0.05));
            Assert.That(Correlation(a.Take(9999).ToArray(), b.Skip(1).ToArray()), Is.EqualTo(0).Within(0.05));
        }

        [Test]
        public void DeterministicLog_AgreesWithMathLog()
        {
            var random = new RandomGenerator(18);
            var arguments = new List<double> { 1, 2, 0.5, Math.E, 1e-30, 1e300, 1.4142135623730951, 1.4142135623730954, 1 - 1e-16, 1 + 2.2e-16, Math.Pow(2, -104) };
            for (int i = 0; i < 10_000; i++)
            {
                arguments.Add(random.NextDouble() + 1e-300);
                arguments.Add(Math.Exp(random.NextDouble() * 1400 - 700));
            }

            double worst = 0;
            foreach (double x in arguments)
            {
                double expected = Math.Log(x);
                double error = expected == 0 ? Math.Abs(RandomGenerator.DeterministicLog(x)) : Math.Abs(RandomGenerator.DeterministicLog(x) / expected - 1);
                worst = Math.Max(worst, error);
            }

            // A few units in the last place: one is 1.1e-16
            Assert.That(worst, Is.LessThan(1e-15));
        }

        [Test]
        public void ArgumentErrors_NameTheParameter()
        {
            var random = new RandomGenerator(19);
            var span = new float[3];

            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextInt(0))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextInt(-1))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextInt(5, 5))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextInt(5, 4))!.ParamName, Is.EqualTo("maxExclusive"));

            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextFloat(1, 1))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextFloat(float.NaN, 1))!.ParamName, Is.EqualTo("minInclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextFloat(0, float.PositiveInfinity))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextFloat(0, float.NaN))!.ParamName, Is.EqualTo("maxExclusive"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.FillUniform(span, 2, 1))!.ParamName, Is.EqualTo("maxExclusive"));

            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextNormal(0, -1))!.ParamName, Is.EqualTo("standardDeviation"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextNormal(0, float.NaN))!.ParamName, Is.EqualTo("standardDeviation"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.FillNormal(span, 0, float.PositiveInfinity))!.ParamName,
                        Is.EqualTo("standardDeviation"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.NextNormal(float.NegativeInfinity, 1))!.ParamName, Is.EqualTo("mean"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => random.FillNormal(span, float.NaN, 1))!.ParamName, Is.EqualTo("mean"));
        }

#if NET
        [Test]
        public void DerivedStreamAndNumbers_AllocateNothing()
        {
            var random = new RandomGenerator(20);
            var values = new float[64];
            var indices = new int[64];
            UseGenerator(random, values, indices, 0);   // the methods are compiled before the measurement

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int step = 1; step < 100; step++)
            {
                UseGenerator(random, values, indices, step);
            }

            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }

        private static void UseGenerator(RandomGenerator random, float[] values, int[] indices, int step)
        {
            random.Reset(RandomGenerator.DeriveSeed(20, 0x5EED, step, 3));
            random.FillNormal(values, 0, 1);
            random.FillUniform(values, -1, 1);
            random.Shuffle<int>(indices);
            values[0] = random.NextNormal() + random.NextFloat() + random.NextInt(5);
        }
#endif

        private static ulong Bits(double value)
        {
            return unchecked((ulong)BitConverter.DoubleToInt64Bits(value));
        }

        private static double Mean(double[] values)
        {
            return values.Average();
        }

        private static double Variance(double[] values)
        {
            double mean = Mean(values);
            return values.Sum(v => (v - mean) * (v - mean)) / values.Length;
        }

        private static double Correlation(double[] a, double[] b)
        {
            double meanA = Mean(a);
            double meanB = Mean(b);
            double covariance = 0;
            for (int i = 0; i < a.Length; i++)
            {
                covariance += (a[i] - meanA) * (b[i] - meanB);
            }

            return covariance / a.Length / Math.Sqrt(Variance(a) * Variance(b));
        }
    }
}
