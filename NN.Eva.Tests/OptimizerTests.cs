using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Optimizers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class OptimizerTests
    {
        private static readonly float[] Start = { 1, -0.5f, 0.25f, -2 };

        // The gradients of six steps: signs change, a zero, small values where ε matters, large ones
        private static readonly float[][] Gradients =
        {
            new[] { 0.5f, -1, 1e-7f, 100 },
            new[] { 0.4f, 2, 1e-7f, -50 },
            new[] { -0.3f, 0, 3e-7f, 80 },
            new[] { 0.2f, -0.5f, -1e-7f, 0 },
            new[] { 0.6f, 1, 2e-7f, -100 },
            new[] { -0.1f, 0.25f, 1e-7f, 10 },
        };

        private static IEnumerable<TestCaseData> Optimizers()
        {
            yield return new TestCaseData(new Func<IOptimizer>(() => new Sgd(0.1))).SetArgDisplayNames("Sgd");
            yield return new TestCaseData(new Func<IOptimizer>(() => new Adam(0.1))).SetArgDisplayNames("Adam");
        }

        [Test]
        public void Sgd_Step_MatchesFormula_Bitwise()
        {
            Parameter parameter = Create(Start);
            var optimizer = new Sgd(0.1);
            var expected = Start.ToArray();
            foreach (float[] gradient in Gradients)
            {
                gradient.CopyTo(parameter.Gradient.Data);
                optimizer.Step(new[] { parameter });
                for (int i = 0; i < expected.Length; i++)
                {
                    expected[i] = (float)(expected[i] - 0.1 * gradient[i]);
                }

                Assert.That(parameter.Value.ToArray(), Is.EqualTo(expected));
                Assert.That(parameter.Gradient.ToArray(), Is.EqualTo(gradient), "the gradient does not change");
            }
        }

        [Test]
        public void Sgd_RandomValues_RoundedOnce()
        {
            // θ − η·g in double, rounded to float once: in float the product and the difference are rounded apart,
            // and η = 0.1 is rounded too, so some of 1000 elements differ by an ulp
            var random = new RandomGenerator(5);
            var parameter = new Parameter("weights", new Shape(1000));
            random.FillNormal(parameter.Value.Data, 0, 1);
            random.FillNormal(parameter.Gradient.Data, 0, 1);
            float[] values = parameter.Value.ToArray();
            float[] gradient = parameter.Gradient.ToArray();

            new Sgd(0.1).Step(new[] { parameter });

            Assert.That(parameter.Value.ToArray(), Is.EqualTo(values.Select((v, i) => (float)(v - 0.1 * gradient[i]))));
        }

        [Test]
        public void Sgd_LearningRate_ChangedBetweenSteps()
        {
            Parameter parameter = Create(new float[] { 1 });
            parameter.Gradient.Fill(1);
            var optimizer = new Sgd(0.25);
            optimizer.Step(new[] { parameter });
            optimizer.LearningRate = 0.5;
            optimizer.Step(new[] { parameter });
            Assert.That(parameter.Value[0], Is.EqualTo(0.25f));
            Assert.That(optimizer.LearningRate, Is.EqualTo(0.5));
        }

        private static IEnumerable<TestCaseData> AdamSettings()
        {
            yield return new TestCaseData(0.001, 0.9, 0.999, 1e-8).SetArgDisplayNames("defaults");
            yield return new TestCaseData(0.1, 0.5, 0.99, 1e-3).SetArgDisplayNames("0.1, 0.5, 0.99, 1e-3");
            yield return new TestCaseData(0.01, 0.0, 0.9, 1e-7).SetArgDisplayNames("0.01, 0, 0.9, 1e-7");
        }

        [TestCaseSource(nameof(AdamSettings))]
        public void Adam_Steps_MatchFormula(double learningRate, double beta1, double beta2, double epsilon)
        {
            Parameter parameter = Create(Start);
            var optimizer = learningRate == 0.001 ? new Adam() : new Adam(learningRate) { Beta1 = beta1, Beta2 = beta2, Epsilon = epsilon };
            var reference = new ReferenceAdam(Start, learningRate, beta1, beta2, epsilon);
            foreach (float[] gradient in Gradients)
            {
                gradient.CopyTo(parameter.Gradient.Data);
                double[] before = parameter.Value.ToArray().Select(v => (double)v).ToArray();
                optimizer.Step(new[] { parameter });
                double[] expected = reference.Step(gradient);
                for (int i = 0; i < Start.Length; i++)
                {
                    // The change of the step with the relative error 10⁻⁶, and the rounding of the value to float
                    double change = expected[i] - before[i];
                    Assert.That(parameter.Value[i], Is.EqualTo(expected[i]).Within(1e-6 * Math.Abs(change) + 2.5e-7), $"step {reference.Steps}, element {i}");
                }

                Assert.That(parameter.Gradient.ToArray(), Is.EqualTo(gradient), "the gradient does not change");
            }
        }

        [Test]
        public void Adam_ConstantGradient_StepsOfLearningRate()
        {
            // m̂ = g and v̂ = g² at every step: the bias correction is exact, the step is η·g / (|g| + ε) ≈ η
            Parameter parameter = Create(new float[] { 1 });
            parameter.Gradient.Fill(0.5f);
            var optimizer = new Adam(0.1);
            foreach (float expected in new[] { 0.9f, 0.8f, 0.7f, 0.6f })
            {
                optimizer.Step(new[] { parameter });
                Assert.That(parameter.Value[0], Is.EqualTo(expected).Within(1e-6));
            }

            // With β changed the correction is the product of β of the steps, so m̂ and v̂ stay g and g²:
            // with the current β to the power t the first step after the change would be 1.38·η
            optimizer.Beta1 = 0.5;
            optimizer.Beta2 = 0.9;
            foreach (float expected in new[] { 0.5f, 0.4f, 0.3f })
            {
                optimizer.Step(new[] { parameter });
                Assert.That(parameter.Value[0], Is.EqualTo(expected).Within(1e-6));
            }
        }

        [Test]
        public void Adam_SameStepsOnEveryPlatform()
        {
            // The hash of the bits of the values after 200 steps with β changed at the step 100: the same on .NET and
            // .NET Framework, x64 and x86 (the tests run on all of them). RandomGenerator gives the same gradients there
            var random = new RandomGenerator(8);
            var parameter = new Parameter("weights", new Shape(64));
            random.FillNormal(parameter.Value.Data, 0, 1);
            var optimizer = new Adam(0.01);
            for (int step = 1; step <= 200; step++)
            {
                if (step == 100)
                {
                    optimizer.Beta1 = 0.8;
                    optimizer.Beta2 = 0.99;
                }

                random.FillNormal(parameter.Gradient.Data, 0, 1);
                optimizer.Step(new[] { parameter });
            }

            long hash = 17;
            foreach (float value in parameter.Value.ToArray())
            {
                hash = unchecked((hash * 31) + BitConverter.ToInt32(BitConverter.GetBytes(value), 0));
            }

            Assert.That(hash, Is.EqualTo(-1236091255300491140L));
        }

        [Test]
        public void Adam_FirstStep_MovesByLearningRate()
        {
            // The first step is η·g / (|g| + ε): about η against the gradient at any scale of g; 0 does not move
            float[] gradient = { 1e-3f, -1e-3f, 1, -1, 1e3f, -1e30f, 0 };
            Parameter parameter = Create(new float[gradient.Length]);
            gradient.CopyTo(parameter.Gradient.Data);
            new Adam(0.01).Step(new[] { parameter });
            Assert.That(parameter.Value.ToArray(), Is.EqualTo(new[] { -0.01f, 0.01f, -0.01f, 0.01f, -0.01f, 0.01f, 0 }).Within(1e-7));
        }

        [Test]
        public void Adam_SettingsChangedBetweenSteps()
        {
            Parameter parameter = Create(Start);
            var optimizer = new Adam(0.01);
            var reference = new ReferenceAdam(Start, 0.01, 0.9, 0.999, 1e-8);
            for (int step = 0; step < Gradients.Length; step++)
            {
                if (step == 3)
                {
                    optimizer.LearningRate = 0.05;
                    optimizer.Beta1 = 0.5;
                    optimizer.Beta2 = 0.9;
                    optimizer.Epsilon = 1e-4;
                    reference = reference.With(0.05, 0.5, 0.9, 1e-4);
                }

                Gradients[step].CopyTo(parameter.Gradient.Data);
                optimizer.Step(new[] { parameter });
                double[] expected = reference.Step(Gradients[step]);
                Assert.That(parameter.Value.ToArray(), Is.EqualTo(expected).Within(1e-6), $"step {step + 1}");
            }
        }

        [TestCaseSource(nameof(Optimizers))]
        public void Step_SkipsFrozenAndBuffers(Func<IOptimizer> create)
        {
            Parameter trained = Create(Start);
            Parameter frozen = Create(Start);
            frozen.Frozen = true;
            var buffer = new Parameter("buffer", new Shape(Start.Length), Initializer.Zeros, 1, 1, trainable: false);
            Start.CopyTo(buffer.Value.Data);
            foreach (Parameter parameter in new[] { trained, frozen, buffer })
            {
                Gradients[0].CopyTo(parameter.Gradient.Data);
            }

            IOptimizer optimizer = create();
            for (int step = 0; step < 3; step++)
            {
                optimizer.Step(new[] { trained, frozen, buffer });
            }

            Assert.That(trained.Value.ToArray(), Is.Not.EqualTo(Start));
            Assert.That(frozen.Value.ToArray(), Is.EqualTo(Start));
            Assert.That(buffer.Value.ToArray(), Is.EqualTo(Start));

            // After unfreezing, the first step of the parameter is the first step of a new optimizer: Adam kept no
            // moments and no count for it
            frozen.Frozen = false;
            optimizer.Step(new[] { frozen });
            Parameter fresh = Create(Start);
            Gradients[0].CopyTo(fresh.Gradient.Data);
            create().Step(new[] { fresh });
            Assert.That(frozen.Value.ToArray(), Is.EqualTo(fresh.Value.ToArray()));
        }

        [Test]
        public void Adam_EachParameterHasItsOwnState()
        {
            Parameter early = Create(Start);
            Parameter late = Create(Start);
            Gradients[0].CopyTo(early.Gradient.Data);
            Gradients[0].CopyTo(late.Gradient.Data);
            var optimizer = new Adam(0.1);
            optimizer.Step(new[] { early });
            optimizer.Step(new[] { early });
            optimizer.Step(new[] { late, early });

            var reference = new ReferenceAdam(Start, 0.1, 0.9, 0.999, 1e-8);
            reference.Step(Gradients[0]);
            Assert.That(late.Value.ToArray(), Is.EqualTo(reference.Values).Within(2.5e-7), "the first step of the late parameter");
            reference.Step(Gradients[0]);
            reference.Step(Gradients[0]);
            Assert.That(early.Value.ToArray(), Is.EqualTo(reference.Values).Within(2.5e-7), "the third step of the early parameter");
        }

        [TestCaseSource(nameof(Optimizers))]
        public void Step_WrongList_Throws_ChangesNothing(Func<IOptimizer> create)
        {
            IOptimizer optimizer = create();
            Parameter first = Create(Start);
            Parameter second = Create(Start);
            Gradients[0].CopyTo(first.Gradient.Data);
            Gradients[0].CopyTo(second.Gradient.Data);

            Assert.That(Assert.Throws<ArgumentNullException>(() => optimizer.Step(null!))!.ParamName, Is.EqualTo("parameters"));
            Assert.That(
                () => optimizer.Step(new[] { first, null! }),
                Throws.ArgumentException.With.Property("ParamName").EqualTo("parameters")
                    .And.Message.StartsWith($"The parameter 1 of the step of {optimizer} is null."));
            Assert.That(
                () => optimizer.Step(new[] { first, second, first }),
                Throws.ArgumentException.With.Property("ParamName").EqualTo("parameters")
                    .And.Message.StartsWith($"The parameter 2 \"weights [4]\" of the step of {optimizer} is in the list twice: list a shared parameter once."));
            Assert.That(first.Value.ToArray(), Is.EqualTo(Start));
            Assert.That(second.Value.ToArray(), Is.EqualTo(Start));

            // The failed steps left no state: the next step is the first one, and the set of the check is empty
            optimizer.Step(new[] { first, second });
            Parameter fresh = Create(Start);
            Gradients[0].CopyTo(fresh.Gradient.Data);
            create().Step(new[] { fresh });
            Assert.That(first.Value.ToArray(), Is.EqualTo(fresh.Value.ToArray()));
            Assert.That(second.Value.ToArray(), Is.EqualTo(fresh.Value.ToArray()));
        }

        [TestCaseSource(nameof(Optimizers))]
        public void Step_EmptyList_ChangesNothing(Func<IOptimizer> create)
        {
            Assert.That(() => create().Step(Array.Empty<Parameter>()), Throws.Nothing);
        }

        [TestCaseSource(nameof(Optimizers))]
        public void LearningRate_Zero_ValuesDoNotChange(Func<IOptimizer> create)
        {
            Parameter parameter = Create(Start);
            Gradients[0].CopyTo(parameter.Gradient.Data);
            IOptimizer optimizer = create();
            optimizer.LearningRate = 0;
            optimizer.Step(new[] { parameter });
            Assert.That(parameter.Value.ToArray(), Is.EqualTo(Start));

            // 0·∞ and 0·NaN are NaN: a non-finite gradient is not hidden by the rate 0, as in PyTorch
            parameter.Gradient.Data[0] = float.PositiveInfinity;
            parameter.Gradient.Data[1] = float.NaN;
            optimizer.Step(new[] { parameter });
            Assert.That(parameter.Value.ToArray().Take(2).All(float.IsNaN), Is.True);
            Assert.That(parameter.Value.ToArray().Skip(2), Is.EqualTo(Start.Skip(2)));
        }

        [TestCaseSource(nameof(Optimizers))]
        public void NaNGradient_GivesNaN_OnlyInItsElement(Func<IOptimizer> create)
        {
            Parameter parameter = Create(Start);
            parameter.Gradient.Fill(1);
            parameter.Gradient.Data[1] = float.NaN;
            create().Step(new[] { parameter });
            Assert.That(float.IsNaN(parameter.Value[1]), Is.True);
            Assert.That(parameter.Value.ToArray().Count(float.IsNaN), Is.EqualTo(1));
        }

        [Test]
        public void Adam_HugeGradient_StopsTheElement()
        {
            // (1 − β₂)·g² beyond float.MaxValue: the step itself is finite, then v is infinite and the element stays
            Parameter parameter = Create(new float[] { 1, 1 });
            parameter.Gradient.Data[0] = 1e21f;
            parameter.Gradient.Data[1] = 1e20f;
            var optimizer = new Adam(0.1);
            optimizer.Step(new[] { parameter });
            Assert.That(parameter.Value.ToArray(), Is.EqualTo(new[] { 0.9f, 0.9f }).Within(1e-6));

            parameter.Gradient.Fill(1);
            optimizer.Step(new[] { parameter });
            Assert.That(parameter.Value[0], Is.EqualTo(0.9f), "v is infinite: the step is 0");
            Assert.That(parameter.Value[1], Is.LessThan(0.9f));
        }

        [Test]
        public void Adam_LastingGradient_AboveRootOfMaxValue_StopsTheElement()
        {
            // v approaches g²: above √float.MaxValue ≈ 1.84·10¹⁹ it becomes infinite after some steps, below it does not
            Parameter parameter = Create(new float[] { 0, 0 });
            parameter.Gradient.Data[0] = 1.9e19f;
            parameter.Gradient.Data[1] = 1.8e19f;
            var optimizer = new Adam(0.1);
            int stoppedAt = -1;
            for (int step = 1; step <= 10000; step++)
            {
                float[] before = parameter.Value.ToArray();
                optimizer.Step(new[] { parameter });
                if (stoppedAt < 0 && parameter.Value[0] == before[0])
                {
                    stoppedAt = step;
                }

                Assert.That(parameter.Value[1], Is.LessThan(before[1]), $"step {step}");
            }

            Assert.That(stoppedAt, Is.InRange(2000, 4000), "(1 − 0.999ᵗ)·1.9² > 3.4 from t ≈ 2858");
        }

        [Test]
        public void Settings_Checked()
        {
            foreach (double wrong in new[] { -1e-300, -1, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
            {
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new Sgd(wrong))!.ParamName, Is.EqualTo("learningRate"), $"Sgd({wrong})");
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new Adam(wrong))!.ParamName, Is.EqualTo("learningRate"), $"Adam({wrong})");
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new Sgd(1).LearningRate = wrong)!.ParamName, Is.EqualTo("value"));
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new Adam().LearningRate = wrong)!.ParamName, Is.EqualTo("value"));
            }

            foreach (double wrong in new[] { -0.1, 1, 1.5, double.NaN, double.PositiveInfinity })
            {
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new Adam().Beta1 = wrong)!.Message, Does.StartWith("The beta of Adam must be from 0 to 1, without 1."), $"β₁ = {wrong}");
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new Adam().Beta2 = wrong)!.ParamName, Is.EqualTo("value"), $"β₂ = {wrong}");
            }

            foreach (double wrong in new[] { 0, -1e-8, double.NaN, double.PositiveInfinity })
            {
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new Adam().Epsilon = wrong)!.Message, Does.StartWith("The epsilon of Adam must be positive and finite."), $"ε = {wrong}");
            }

            // −0 is +0, as in the settings of the activations
            var adam = new Adam(-0.0) { Beta1 = -0.0 };
            Assert.That(adam.ToString(), Is.EqualTo("Adam(learningRate: 0, beta1: 0, beta2: 0.999, epsilon: 1E-08)"));
            var sgd = new Sgd(1) { LearningRate = -0.0 };
            Assert.That(sgd.ToString(), Is.EqualTo("Sgd(learningRate: 0)"));
        }

        [Test]
        public void Defaults_AndToString()
        {
            var adam = new Adam();
            Assert.That(adam.LearningRate, Is.EqualTo(0.001));
            Assert.That(adam.Beta1, Is.EqualTo(0.9));
            Assert.That(adam.Beta2, Is.EqualTo(0.999));
            Assert.That(adam.Epsilon, Is.EqualTo(1e-8));
            Assert.That(adam.ToString(), Is.EqualTo("Adam(learningRate: 0.001, beta1: 0.9, beta2: 0.999, epsilon: 1E-08)"));
            Assert.That(new Adam(2e-4) { Beta1 = 0.5 }.ToString(), Is.EqualTo("Adam(learningRate: 0.0002, beta1: 0.5, beta2: 0.999, epsilon: 1E-08)"));
            Assert.That(new Sgd(0.01).ToString(), Is.EqualTo("Sgd(learningRate: 0.01)"));
        }

#if NET
        [TestCaseSource(nameof(Optimizers))]
        public void Step_AllocatesNothing_AfterTheFirst(Func<IOptimizer> create)
        {
            Parameter[] parameters = { Create(Start), Create(Start), Create(Start) };
            parameters[2].Frozen = true;
            IOptimizer optimizer = create();
            optimizer.Step(parameters);

            long before = GC.GetAllocatedBytesForCurrentThread();
            optimizer.Step(parameters);
            optimizer.Step(parameters);
            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }
#endif

        private static Parameter Create(float[] values)
        {
            var parameter = new Parameter("weights", new Shape(values.Length));
            values.CopyTo(parameter.Value.Data);
            return parameter;
        }

        /// <summary>
        /// Adam by the formula of the paper, in double: m̂ = m / (1 − β₁ᵗ), v̂ = v / (1 − β₂ᵗ), θ ← θ − η·m̂ / (√v̂ + ε).
        /// With β changed between the steps βᵗ is the product of β of the steps: the exact bias of the moments.
        /// The values are rounded to float after each step, as in a parameter
        /// </summary>
        private sealed class ReferenceAdam
        {
            private readonly double _learningRate;
            private readonly double _beta1;
            private readonly double _beta2;
            private readonly double _epsilon;
            private readonly double[] _first;
            private readonly double[] _second;
            private double _firstPower;
            private double _secondPower;

            public ReferenceAdam(float[] values, double learningRate, double beta1, double beta2, double epsilon)
                : this(values.Select(v => (double)v).ToArray(), new double[values.Length], new double[values.Length], 0, 1, 1, learningRate, beta1, beta2, epsilon)
            {
            }

            private ReferenceAdam(
                double[] values, double[] first, double[] second, int steps, double firstPower, double secondPower, double learningRate, double beta1, double beta2, double epsilon)
            {
                Values = values;
                _first = first;
                _second = second;
                Steps = steps;
                _firstPower = firstPower;
                _secondPower = secondPower;
                _learningRate = learningRate;
                _beta1 = beta1;
                _beta2 = beta2;
                _epsilon = epsilon;
            }

            public double[] Values { get; }

            public int Steps { get; private set; }

            /// <summary>
            /// The same state with other settings
            /// </summary>
            public ReferenceAdam With(double learningRate, double beta1, double beta2, double epsilon)
            {
                return new ReferenceAdam(Values, _first, _second, Steps, _firstPower, _secondPower, learningRate, beta1, beta2, epsilon);
            }

            public double[] Step(float[] gradient)
            {
                Steps++;
                _firstPower *= _beta1;
                _secondPower *= _beta2;
                for (int i = 0; i < Values.Length; i++)
                {
                    double g = gradient[i];
                    _first[i] = _beta1 * _first[i] + (1 - _beta1) * g;
                    _second[i] = _beta2 * _second[i] + (1 - _beta2) * g * g;
                    double firstUnbiased = _first[i] / (1 - _firstPower);
                    double secondUnbiased = _second[i] / (1 - _secondPower);
                    Values[i] = (float)(Values[i] - _learningRate * firstUnbiased / (Math.Sqrt(secondUnbiased) + _epsilon));
                }

                return Values.ToArray();
            }
        }
    }
}
