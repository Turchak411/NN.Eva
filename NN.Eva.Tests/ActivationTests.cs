using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Layers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class ActivationTests
    {
        private const double SqrtTwoOverPi = 0.79788456080286535588;
        private const double InverseSqrtTwoPi = 0.39894228040143267794;

        private static readonly PassContext Context = new PassContext(PassMode.Training, new RandomGenerator(1));

        // On both sides of zero, near it and far from it
        private static readonly float[] Points = { -5, -3, -1, -0.5f, -0.1f, 0, 0.1f, 0.5f, 1, 3, 5 };

        // Φ(x) of the points for the exact GELU, .NET has no erf. Computed by the Taylor series of erf with 800 decimal
        // digits (BigInteger) for the float values of the points, as the values of SpecialFunctionsTests
        private static readonly Dictionary<float, double> NormalCdf = new Dictionary<float, double>
        {
            [-5] = 2.866515718791939E-07,
            [-3] = 0.0013498980316300946,
            [-1] = 0.15865525393145705,
            [-0.5f] = 0.3085375387259869,
            [-0.1f] = 0.4601721621314656,
            [0] = 0.5,
            [0.1f] = 0.5398278378685344,
            [0.5f] = 0.6914624612740131,
            [1] = 0.8413447460685429,
            [3] = 0.9986501019683699,
            [5] = 0.9999997133484281,
        };

        private static IEnumerable<Activation> AllActivations()
        {
            return Functions().Select(function => function.Activation);
        }

        /// <summary>
        /// All the functions, and whether the derivative has a kink at zero: ReLU, LeakyReLU and ELU with α ≠ 1.
        /// The kink is named here, not recognized by the name of the function
        /// </summary>
        private static IEnumerable<(Activation Activation, bool Kink)> Functions()
        {
            yield return (Activation.Linear, false);
            yield return (Activation.Sigmoid, false);
            yield return (Activation.Tanh, false);
            yield return (Activation.Relu, true);
            yield return (Activation.LeakyRelu(0.2f), true);
            yield return (Activation.Elu(), false);
            yield return (Activation.Elu(0.5f), true);
            yield return (Activation.Gelu(), false);
            yield return (Activation.Gelu(GeluApproximation.Tanh), false);
            yield return (Activation.Silu, false);
            yield return (Activation.Softmax(), false);
        }

        /// <summary>
        /// The element-wise functions with their formulas in double: the function, the derivative and the absolute
        /// tolerance of the gradient relative to |g|
        /// </summary>
        private static IEnumerable<TestCaseData> ElementwiseCases()
        {
            yield return Case(Activation.Linear, x => x, x => 1, 0);
            yield return Case(Activation.Sigmoid, Sigmoid, x => Sigmoid(x) * Sigmoid(-x), 0);
            yield return Case(Activation.Tanh, Math.Tanh, TanhDerivative, 0);
            yield return Case(Activation.Relu, x => Math.Max(x, 0), x => x > 0 ? 1 : 0, 0);
            yield return Case(Activation.LeakyRelu(0.2f), x => x > 0 ? x : 0.2f * x, x => x > 0 ? 1 : 0.2f, 0);
            yield return Case(Activation.LeakyRelu(-0.5f), x => x > 0 ? x : -0.5 * x, x => x > 0 ? 1 : -0.5, 0);
            yield return Case(Activation.Elu(), x => x > 0 ? x : Math.Exp(x) - 1, x => x > 0 ? 1 : Math.Exp(x), 0);
            yield return Case(Activation.Elu(0.5f), x => x > 0 ? x : 0.5 * (Math.Exp(x) - 1), x => x > 0 ? 1 : 0.5 * Math.Exp(x), 0);
            yield return Case(
                Activation.Gelu(),
                x => x * NormalCdf[(float)x],
                x => NormalCdf[(float)x] + x * InverseSqrtTwoPi * Math.Exp(-x * x / 2),
                0);
            yield return Case(Activation.Gelu(GeluApproximation.Tanh), GeluTanh, GeluTanhDerivative, 0);
            yield return Case(Activation.Silu, x => x * Sigmoid(x), x => Sigmoid(x) * (1 + x * (1 - Sigmoid(x))), 2e-7);
        }

        private static IEnumerable<TestCaseData> GradientCheckCases()
        {
            // The functions with a kink at zero are checked on inputs farther than the step from it (1.5)
            foreach ((Activation activation, bool kink) in Functions())
            {
                yield return new TestCaseData(activation, kink).SetArgDisplayNames(activation.ToString());
            }
        }

        [Test]
        public void Factory_NamesAndInstances()
        {
            Assert.That(AllActivations().Select(activation => activation.ToString()), Is.EqualTo(new[]
            {
                "Linear", "Sigmoid", "Tanh", "Relu", "LeakyRelu(0.2)", "Elu", "Elu(0.5)", "Gelu", "Gelu(Tanh)", "Silu", "Softmax",
            }));

            Activation tanh = Activation.Tanh;
            Assert.That(Activation.Tanh, Is.SameAs(tanh));
            Assert.That(Activation.Elu(1), Is.SameAs(Activation.Elu()));
            Assert.That(Activation.Gelu(GeluApproximation.None), Is.SameAs(Activation.Gelu()));
            Activation geluTanh = Activation.Gelu(GeluApproximation.Tanh);
            Assert.That(Activation.Gelu(GeluApproximation.Tanh), Is.SameAs(geluTanh));
            Activation softmax = Activation.Softmax();
            Assert.That(Activation.Softmax(), Is.SameAs(softmax));
            Assert.That(Activation.LeakyRelu(-0f).ToString(), Is.EqualTo("LeakyRelu(0)"));
            Assert.That(Activation.Elu(-0f).ToString(), Is.EqualTo("Elu(0)"));
            Assert.That(Activation.LeakyRelu(0.01f).ToString(), Is.EqualTo("LeakyRelu(0.01)"));
        }

        [Test]
        public void Factory_WrongSettings_Throw()
        {
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Activation.LeakyRelu(float.NaN))!.ParamName, Is.EqualTo("negativeSlope"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Activation.LeakyRelu(float.PositiveInfinity))!.ParamName, Is.EqualTo("negativeSlope"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Activation.Elu(float.NegativeInfinity))!.ParamName, Is.EqualTo("alpha"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Activation.Elu(float.NaN))!.ParamName, Is.EqualTo("alpha"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Activation.Gelu((GeluApproximation)2))!.ParamName, Is.EqualTo("approximation"));
        }

        [TestCaseSource(nameof(AllActivations))]
        public void NoParameters_NoState_SameShape(Activation activation)
        {
            Assert.That(activation.Parameters, Is.Empty);
            Assert.That(activation.Parameters, Is.Not.InstanceOf<Parameter[]>());
            Assert.That(activation.Build(new[] { new Shape(7) }), Is.EqualTo(new Shape(7)));
            Assert.That(activation.Build(new[] { new Shape(2, 3, 4) }), Is.EqualTo(new Shape(2, 3, 4)));
            Assert.That(activation.CreateState(new[] { new Shape(7) }, 16), Is.Null);
        }

        [TestCaseSource(nameof(ElementwiseCases))]
        public void Elementwise_ControlPoints_AsFormula(Activation activation, Func<double, double> function, Func<double, double> derivative, double gradientTolerance)
        {
            var input = new Tensor(new Shape(1, Points.Length), Points);
            float[] gradient = Points.Select((_, i) => 1 + 0.25f * i).ToArray();

            float[] output = Forward(activation, input).ToArray();
            float[] inputGradient = Backward(activation, input, gradient);

            for (int i = 0; i < Points.Length; i++)
            {
                double x = Points[i];
                AssertClose(output[i], function(x), 0, $"{activation}({x})");
                AssertClose(inputGradient[i], gradient[i] * derivative(x), gradientTolerance * gradient[i], $"{activation}'({x})");
            }
        }

        [Test]
        public void Elementwise_Rank3AndRank2_SameValues()
        {
            float[] values = { -2, -0.5f, 0.3f, 1, 4, -1 };
            foreach (Activation activation in AllActivations().Where(activation => activation != Activation.Softmax()))
            {
                float[] rank2 = Forward(activation, new Tensor(new Shape(2, 3), values)).ToArray();
                float[] rank3 = Forward(activation, new Tensor(new Shape(1, 2, 3), values)).ToArray();
                float[] flat = Forward(activation, new Tensor(new Shape(6, 1), values)).ToArray();

                Assert.That(rank3, Is.EqualTo(rank2), activation.ToString());
                Assert.That(flat, Is.EqualTo(rank2), activation.ToString());
            }
        }

        [Test]
        public void Relu_NaNStaysNaN_NegativeZeroGivesZero()
        {
            float[] output = Forward(Activation.Relu, new Tensor(new Shape(1, 2), new[] { float.NaN, -0f })).ToArray();

            Assert.That(output[0], Is.NaN);
            Assert.That(BitConverter.GetBytes(output[1]), Is.EqualTo(BitConverter.GetBytes(0f)));
        }

        [TestCaseSource(nameof(AllActivations))]
        public void NaN_GivesNaN_InOutputAndGradient(Activation activation)
        {
            var input = new Tensor(new Shape(1, 2), new[] { float.NaN, 1 });

            float[] output = Forward(activation, input).ToArray();
            float[] inputGradient = Backward(activation, input, new float[] { 0.5f, 1 });

            Assert.That(output[0], Is.NaN);
            if (activation == Activation.Linear)
            {
                // The derivative 1 does not depend on the input
                Assert.That(inputGradient[0], Is.EqualTo(0.5f));
            }
            else
            {
                Assert.That(inputGradient[0], Is.NaN);
            }
        }

        [Test]
        public void ReluFamily_NaN_GivesNaNGradient_NotZeroOrSlope()
        {
            // PyTorch gives g for ReLU and a·g for LeakyReLU: here NaN does not vanish in the backward pass
            var input = new Tensor(new Shape(1, 3), new[] { float.NaN, -1, 2 });
            foreach (Activation activation in new[] { Activation.Relu, Activation.LeakyRelu(0.2f), Activation.LeakyRelu(0) })
            {
                float[] inputGradient = Backward(activation, input, new float[] { 3, 3, 3 });

                Assert.That(inputGradient[0], Is.NaN, activation.ToString());
                Assert.That(inputGradient[2], Is.EqualTo(3), activation.ToString());
            }
        }

        /// <summary>
        /// All the functions and the bounds of the settings for which the class promises finite values: the slope of
        /// LeakyReLU and α of ELU in [−1, 1]
        /// </summary>
        private static IEnumerable<Activation> FiniteCases()
        {
            return AllActivations().Concat(new[] { Activation.LeakyRelu(-1), Activation.LeakyRelu(1), Activation.Elu(-1) });
        }

        // Stability: the plan asks for ±100; the limits of float as well. The gradient by the output up to
        // float.MaxValue / 2 at the largest derivatives: GELU at √2 (1.13) and SiLU at 2.4 (1.1)
        [TestCaseSource(nameof(FiniteCases))]
        public void LargeInputs_FiniteOutputAndGradient(Activation activation)
        {
            float[] values = { -100, 100, -float.MaxValue, float.MaxValue, -30, 30, 1.4142135f, 2.3994f, -1.4142135f, 1.4142135f };
            var input = new Tensor(new Shape(values.Length / 2, 2), values);
            float[] small = { 1, -1, 0.5f, 2, 1, 1, 1, -1, 1, 1 };
            float[] large = values.Select((_, i) => i % 2 == 0 ? float.MaxValue / 2 : -float.MaxValue / 2).ToArray();

            float[] output = Forward(activation, input).ToArray();
            Assert.That(output.All(IsFinite), Is.True, string.Join(", ", output));
            foreach (float[] gradient in new[] { small, large })
            {
                float[] inputGradient = Backward(activation, input, gradient);
                Assert.That(inputGradient.All(IsFinite), Is.True, string.Join(", ", inputGradient));
            }
        }

        [Test]
        public void SettingsAboveOne_MayOverflow_AsDocumented()
        {
            // The promise of finite values is for the settings in [−1, 1] only
            Assert.That(Forward1(Activation.LeakyRelu(2), -float.MaxValue), Is.EqualTo(float.NegativeInfinity));
            float[] gradient = Backward(Activation.Elu(1e38f), new Tensor(new Shape(1, 1), new[] { -1f }), new float[] { 10 });
            Assert.That(gradient[0], Is.EqualTo(float.PositiveInfinity));
        }

        [Test]
        public void SigmoidTanh_Saturation_DerivativeKeepsRelativeAccuracy()
        {
            // By the output, y·(1 − y) and 1 − y² give 0 here: y rounds to ±1
            float[] sigmoidPoints = { 10, 14, 16, 17, 20, 40, 80, -17, -80 };
            float[] sigmoidGradient = Backward(Activation.Sigmoid, new Tensor(new Shape(1, sigmoidPoints.Length), sigmoidPoints), sigmoidPoints.Select(_ => 1f).ToArray());
            for (int i = 0; i < sigmoidPoints.Length; i++)
            {
                double x = sigmoidPoints[i];
                AssertClose(sigmoidGradient[i], Sigmoid(x) * Sigmoid(-x), 0, $"σ'({x})");
            }

            float[] tanhPoints = { 5, 8.5f, 10, 20, 40, -10, -40 };
            float[] tanhGradient = Backward(Activation.Tanh, new Tensor(new Shape(1, tanhPoints.Length), tanhPoints), tanhPoints.Select(_ => 2f).ToArray());
            for (int i = 0; i < tanhPoints.Length; i++)
            {
                AssertClose(tanhGradient[i], 2 * TanhDerivative(tanhPoints[i]), 0, $"tanh'({tanhPoints[i]})");
            }
        }

        [Test]
        public void LargeInputs_SaturatedValues()
        {
            Assert.That(Forward1(Activation.Sigmoid, 100), Is.EqualTo(1));
            Assert.That(Forward1(Activation.Sigmoid, -100), Is.GreaterThan(0).And.LessThan(1e-43));
            Assert.That(Forward1(Activation.Tanh, -100), Is.EqualTo(-1));
            Assert.That(Forward1(Activation.Elu(), -100), Is.EqualTo(-1));
            Assert.That(Forward1(Activation.Elu(0.5f), -100), Is.EqualTo(-0.5f));
            Assert.That(Forward1(Activation.Gelu(), -100), Is.Zero);
            Assert.That(Forward1(Activation.Gelu(), 100), Is.EqualTo(100));
            Assert.That(Forward1(Activation.Gelu(GeluApproximation.Tanh), -100), Is.Zero);
            Assert.That(Forward1(Activation.Gelu(GeluApproximation.Tanh), 100), Is.EqualTo(100));
            Assert.That(Forward1(Activation.Silu, 100), Is.EqualTo(100));
            Assert.That(Forward1(Activation.Silu, -100), Is.LessThan(0).And.GreaterThan(-1e-40));
        }

        [Test]
        public void Elu_KeepsRelativeAccuracy()
        {
            // eˣ − 1 near zero and the derivative α·eˣ far from it: in float, eˣ − 1 and y + α would lose the digits
            AssertClose(Forward1(Activation.Elu(), -1e-4f), Math.Exp(-1e-4f) - 1, 0, "elu(-1e-4)");

            // Math.Exp(x) − 1 in double would lose them too: 2·10⁻⁵ of relative error at −10⁻¹², all at −10⁻²⁰
            foreach (float x in new[] { -1e-7f, -1e-10f, -1e-12f, -1e-20f, -1e-30f })
            {
                double exact = x + (double)x * x / 2;
                AssertClose(Forward1(Activation.Elu(), x), exact, 0, $"elu({x})");
                AssertClose(Forward1(Activation.Elu(0.5f), x), 0.5 * exact, 0, $"elu_0.5({x})");
            }

            Assert.That(BitConverter.GetBytes(Forward1(Activation.Elu(), -0f)), Is.EqualTo(BitConverter.GetBytes(-0f)));
            var input = new Tensor(new Shape(1, 2), new[] { -10f, -15f });
            float[] gradient = Backward(Activation.Elu(0.5f), input, new float[] { 1, 2 });
            AssertClose(gradient[0], 0.5 * Math.Exp(-10), 0, "elu'(-10)");
            AssertClose(gradient[1], 2 * 0.5 * Math.Exp(-15), 0, "elu'(-15)");
        }

        [Test]
        public void Softmax_LongRow_SumInDouble()
        {
            // e⁻²⁰ ≈ 2·10⁻⁹ is below half of the step of float at 1: a sum in float would stay 1 and give y₀ = 1
            const int count = 100_000;
            var values = new float[count + 1];
            for (int i = 1; i <= count; i++)
            {
                values[i] = -20;
            }

            float[] output = Forward(Activation.Softmax(), new Tensor(new Shape(1, count + 1), values)).ToArray();

            double e = Math.Exp(-20f);
            AssertClose(output[0], 1 / (1 + count * e), 0, "the largest");
            AssertClose(output[1], e / (1 + count * e), 0, "a small one");
        }

        [Test]
        public void SigmoidSiluGelu_SmallValuesKeepRelativeAccuracy()
        {
            // 1 − σ(x) or 1 + tanh(u) in float would lose these values: they are below the step of float at 1
            AssertClose(Forward1(Activation.Sigmoid, -20), Sigmoid(-20), 0, "σ(-20)");
            AssertClose(Forward1(Activation.Silu, -20), -20 * Sigmoid(-20), 0, "silu(-20)");
            AssertClose(Forward1(Activation.Gelu(GeluApproximation.Tanh), -5), GeluTanh(-5), 0, "gelu_tanh(-5)");
            AssertClose(Forward1(Activation.Gelu(), -10), -10 * 7.619853024160525E-24, 0, "gelu(-10)");
        }

        [Test]
        public void Softmax_RowsAsFormula()
        {
            float[] values = { 1, 2, 3, -1, 0, 0.5f, 10, 10, 10, -3, 7, 0 };
            foreach (Shape shape in new[] { new Shape(4, 3), new Shape(2, 2, 3) })
            {
                float[] output = Forward(Activation.Softmax(), new Tensor(shape, values)).ToArray();

                for (int row = 0; row < 4; row++)
                {
                    double sum = 0;
                    for (int i = 0; i < 3; i++)
                    {
                        sum += Math.Exp(values[row * 3 + i]);
                    }

                    for (int i = 0; i < 3; i++)
                    {
                        AssertClose(output[row * 3 + i], Math.Exp(values[row * 3 + i]) / sum, 0, $"row {row}, {i}");
                    }

                    Assert.That(output.Skip(row * 3).Take(3).Sum(v => (double)v), Is.EqualTo(1).Within(2e-7));
                }
            }
        }

        [Test]
        public void Softmax_GradientAsFormula()
        {
            float[] values = { 1, 2, 3, -1, 0, 0.5f };
            float[] gradient = { 0.5f, -1, 2, 1, 1, -3 };
            var input = new Tensor(new Shape(2, 3), values);
            float[] output = Forward(Activation.Softmax(), input).ToArray();

            float[] inputGradient = Backward(Activation.Softmax(), input, gradient);

            for (int row = 0; row < 2; row++)
            {
                double dot = 0;
                for (int i = 0; i < 3; i++)
                {
                    dot += (double)gradient[row * 3 + i] * output[row * 3 + i];
                }

                for (int i = 0; i < 3; i++)
                {
                    int k = row * 3 + i;
                    AssertClose(inputGradient[k], output[k] * (gradient[k] - dot), 0, $"row {row}, {i}");
                }
            }
        }

        [Test]
        public void Softmax_LargeLogits_MaskedPosition_RowOfOne()
        {
            float[] large = Forward(Activation.Softmax(), new Tensor(new Shape(1, 3), new float[] { 100, -100, 0 })).ToArray();
            Assert.That(large[0], Is.EqualTo(1));
            Assert.That(large[1], Is.Zero);
            AssertClose(large[2], Math.Exp(-100), 0.05 * Math.Exp(-100), "e^-100: a subnormal float");

            // −∞ is a masked position: its probability and gradient are 0
            var masked = new Tensor(new Shape(1, 3), new[] { 1, float.NegativeInfinity, 2 });
            float[] maskedOutput = Forward(Activation.Softmax(), masked).ToArray();
            float[] maskedGradient = Backward(Activation.Softmax(), masked, new float[] { 1, 5, -1 });
            Assert.That(maskedOutput[1], Is.Zero);
            AssertClose(maskedOutput[0], 1 / (1 + Math.E), 0, "masked row");
            Assert.That(maskedGradient[1], Is.Zero);

            var single = new Tensor(new Shape(3, 1), new float[] { -5, 0, 100 });
            Assert.That(Forward(Activation.Softmax(), single).ToArray(), Is.All.EqualTo(1));
            Assert.That(Backward(Activation.Softmax(), single, new float[] { 1, 2, 3 }), Is.All.Zero);
        }

        [TestCaseSource(nameof(GradientCheckCases))]
        public void GradientCheck_Passes(Activation activation, bool awayFromZero)
        {
            foreach (Shape shape in new[] { new Shape(4, 6), new Shape(2, 3, 5) })
            {
                Tensor input = Normal(shape, shape.Rank, awayFromZero);
                foreach (PassMode mode in new[] { PassMode.Training, PassMode.Inference })
                {
                    GradientCheckResult result = new GradientChecker { Mode = mode }.CheckLayer(activation, new[] { input });

                    Assert.That(result.Passed, $"{activation} {shape} {mode}: {result}");
                    Assert.That(result.Worst.Error, Is.LessThan(1e-3), $"{activation} {shape} {mode}: {result}");
                    Assert.That(result.CheckedCount, Is.EqualTo(shape.ElementCount));
                }
            }
        }

        [Test]
        public void Build_NotNeeded_DoesNotFixShape()
        {
            Activation tanh = Activation.Tanh;
            tanh.Build(new[] { new Shape(3) });

            float[] output = Forward(tanh, new Tensor(new Shape(2, 5))).ToArray();

            Assert.That(output, Is.All.Zero);
        }

        [Test]
        public void Build_WrongArguments_Throw()
        {
            Activation tanh = Activation.Tanh;

            Assert.That(() => tanh.Build(null!), Throws.ArgumentNullException);
            Assert.That(() => tanh.Build(new Shape[] { null! }), Throws.ArgumentNullException);
            Assert.That(() => tanh.Build(new[] { new Shape(3), new Shape(3) }), Throws.ArgumentException
                .With.Message.StartsWith("The number of inputs of Tanh must be 1; it is 2.")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
            Assert.That(() => tanh.CreateState(Array.Empty<Shape>(), 1), Throws.ArgumentException
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
            Assert.That(() => tanh.CreateState(new[] { new Shape(3) }, 0), Throws.TypeOf<ArgumentOutOfRangeException>()
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("batchSize"));
        }

        [Test]
        public void Forward_WrongArguments_Throw()
        {
            Activation softmax = Activation.Softmax();
            var input = new Tensor(new Shape(2, 3));
            Tensor[] inputs = { input };
            var output = new Tensor(new Shape(2, 3));

            Assert.That(() => softmax.Forward(null!, output, null, Context), Throws.ArgumentNullException);
            Assert.That(() => softmax.Forward(new Tensor[] { null! }, output, null, Context), Throws.ArgumentNullException);
            Assert.That(() => softmax.Forward(inputs, null!, null, Context), Throws.ArgumentNullException);
            Assert.That(() => softmax.Forward(inputs, output, null, null!), Throws.ArgumentNullException);
            Assert.That(() => softmax.Forward(new[] { input, input }, output, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The number of inputs of Softmax must be 1; it is 2."));
            Assert.That(() => softmax.Forward(new[] { new Tensor(new Shape(6)) }, new Tensor(new Shape(6)), null, Context), Throws.ArgumentException
                .With.Message.StartsWith("Softmax expects the input [batch, ...]: the batch first and the rank at least 2; the input is [6].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(() => softmax.Forward(inputs, new Tensor(new Shape(3, 2)), null, Context), Throws.ArgumentException
                .With.Message.StartsWith("For the input [2, 3] the output of Softmax must be [2, 3]; it is [3, 2].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => softmax.Forward(inputs, input, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("In Softmax, the output overlaps the input")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
        }

        [Test]
        public void Backward_WrongArguments_Throw_BeforeWriting()
        {
            Activation sigmoid = Activation.Sigmoid;
            var shape = new Shape(2, 3);
            Tensor[] inputs = { new Tensor(shape, new float[] { 1, 2, 3, 4, 5, 6 }) };
            var output = new Tensor(shape);
            var outputGradient = new Tensor(shape);
            var inputGradient = new Tensor(shape);
            inputGradient.Fill(7);
            Tensor?[] inputGradients = { inputGradient };
            Tensor?[] none = Array.Empty<Tensor?>();

            Assert.That(() => sigmoid.Backward(null!, output, outputGradient, inputGradients, none, null, Context), Throws.ArgumentNullException);
            Assert.That(Assert.Throws<ArgumentNullException>(() => sigmoid.Backward(inputs, null!, outputGradient, inputGradients, none, null, Context))!.ParamName, Is.EqualTo("output"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => sigmoid.Backward(inputs, output, null!, inputGradients, none, null, Context))!.ParamName, Is.EqualTo("outputGradient"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => sigmoid.Backward(inputs, output, outputGradient, null!, none, null, Context))!.ParamName, Is.EqualTo("inputGradients"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => sigmoid.Backward(inputs, output, outputGradient, inputGradients, null!, null, Context))!.ParamName, Is.EqualTo("parameterGradients"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => sigmoid.Backward(inputs, output, outputGradient, inputGradients, none, null, null!))!.ParamName, Is.EqualTo("context"));

            Assert.That(() => sigmoid.Backward(inputs, output, new Tensor(new Shape(3, 2)), inputGradients, none, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The gradient by the output of Sigmoid must have the shape of the output [2, 3]; it is [3, 2].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("outputGradient"));
            Assert.That(() => sigmoid.Backward(inputs, output, outputGradient, new Tensor?[] { inputGradient, null }, none, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The number of gradients by the inputs of Sigmoid must be 1; it is 2.")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => sigmoid.Backward(inputs, output, outputGradient, inputGradients, new Tensor?[] { null }, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The number of gradients by the parameters of Sigmoid must be 0; it is 1.")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => sigmoid.Backward(inputs, output, outputGradient, new Tensor?[] { new Tensor(new Shape(6, 1)) }, none, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The gradient of Sigmoid by the input must have the shape [2, 3]; it is [6, 1].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => sigmoid.Backward(inputs, new Tensor(new Shape(2, 2)), outputGradient, inputGradients, none, null, Context), Throws.ArgumentException
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));

            foreach (Tensor overlapped in new[] { inputs[0], output, outputGradient })
            {
                Assert.That(() => sigmoid.Backward(inputs, output, outputGradient, new Tensor?[] { overlapped }, none, null, Context), Throws.ArgumentException
                    .With.Message.StartsWith("In Sigmoid, the gradient by the input overlaps")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            }

            Assert.That(inputGradient.ToArray(), Is.All.EqualTo(7));
        }

        [Test]
        public void Backward_InputGradientNotNeeded_DoesNothing()
        {
            var input = new Tensor(new Shape(2, 3));
            var output = new Tensor(new Shape(2, 3));

            Assert.That(
                () => Activation.Tanh.Backward(new[] { input }, output, output, new Tensor?[] { null }, Array.Empty<Tensor?>(), null, Context),
                Throws.Nothing);
        }

        [Test]
        public void PartialBatch_Views()
        {
            // The last batch of an epoch: the views of the first rows of the tensors of the pass
            float[] values = { -1, 2, 0.5f, 3, -4, 1 };
            var input = new Tensor(new Shape(3, 2), values);
            var output = new Tensor(new Shape(3, 2));
            output.Fill(9);

            Activation.Softmax().Forward(new[] { input.Slice(0, 2) }, output.Slice(0, 2), null, Context);

            float[] whole = Forward(Activation.Softmax(), new Tensor(new Shape(2, 2), values.Take(4).ToArray())).ToArray();
            Assert.That(output.Slice(0, 2).ToArray(), Is.EqualTo(whole));
            Assert.That(output.Slice(2, 1).ToArray(), Is.All.EqualTo(9));
        }

#if NET
        [Test]
        public void ForwardAndBackward_AllocateNothing()
        {
            Activation[] activations = AllActivations().ToArray();
            var shape = new Shape(8, 16);
            Tensor[] inputs = { Normal(shape, 3, awayFromZero: false) };
            var output = new Tensor(shape);
            var outputGradient = new Tensor(shape);
            outputGradient.Fill(1);
            Tensor?[] inputGradients = { new Tensor(shape) };
            Tensor?[] none = Array.Empty<Tensor?>();
            foreach (Activation activation in activations)
            {
                // The methods are compiled before the measurement
                activation.Forward(inputs, output, null, Context);
                activation.Backward(inputs, output, outputGradient, inputGradients, none, null, Context);
            }

            long before = GC.GetAllocatedBytesForCurrentThread();
            foreach (Activation activation in activations)
            {
                activation.Forward(inputs, output, null, Context);
                activation.Backward(inputs, output, outputGradient, inputGradients, none, null, Context);
            }

            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }
#endif

        private static TestCaseData Case(Activation activation, Func<double, double> function, Func<double, double> derivative, double gradientTolerance)
        {
            return new TestCaseData(activation, function, derivative, gradientTolerance).SetArgDisplayNames(activation.ToString());
        }

        private static double Sigmoid(double x)
        {
            return 1 / (1 + Math.Exp(-x));
        }

        /// <summary>
        /// 1 − tanh²(x) = 1 / cosh²(x): without the loss of digits of 1 − tanh² for large |x|
        /// </summary>
        private static double TanhDerivative(double x)
        {
            double cosh = Math.Cosh(x);
            return 1 / (cosh * cosh);
        }

        /// <summary>
        /// GELU by tanh in the form of PyTorch: ½·x·(1 + tanh u), the function uses σ(2u) instead
        /// </summary>
        private static double GeluTanh(double x)
        {
            return 0.5 * x * (1 + Math.Tanh(SqrtTwoOverPi * (x + 0.044715 * x * x * x)));
        }

        private static double GeluTanhDerivative(double x)
        {
            double t = Math.Tanh(SqrtTwoOverPi * (x + 0.044715 * x * x * x));
            return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * SqrtTwoOverPi * (1 + 3 * 0.044715 * x * x);
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        /// <summary>
        /// |actual − expected| ≤ 1e-6·|expected| + <paramref name="absolute"/>: about eight steps of float
        /// </summary>
        private static void AssertClose(float actual, double expected, double absolute, string what)
        {
            Assert.That((double)actual, Is.EqualTo(expected).Within(1e-6 * Math.Abs(expected) + absolute), what);
        }

        private static Tensor Forward(Activation activation, Tensor input)
        {
            var output = new Tensor(input.Shape);
            activation.Forward(new[] { input }, output, null, Context);
            return output;
        }

        private static float Forward1(Activation activation, float x)
        {
            return Forward(activation, new Tensor(new Shape(1, 1), new[] { x }))[0, 0];
        }

        private static float[] Backward(Activation activation, Tensor input, float[] gradient)
        {
            Tensor output = Forward(activation, input);
            var outputGradient = new Tensor(input.Shape, gradient);
            var inputGradient = new Tensor(input.Shape);
            inputGradient.Fill(float.NaN);
            activation.Backward(new[] { input }, output, outputGradient, new Tensor?[] { inputGradient }, Array.Empty<Tensor?>(), null, Context);
            return inputGradient.ToArray();
        }

        /// <summary>
        /// Values of N(0, 2²); away from zero — moved to |x| ≥ 0.1, farther than the step of the gradient check
        /// </summary>
        private static Tensor Normal(Shape shape, long seed, bool awayFromZero)
        {
            var tensor = new Tensor(shape);
            new RandomGenerator(seed).FillNormal(tensor.Data, 0, 2);
            if (awayFromZero)
            {
                Span<float> data = tensor.Data;
                for (int i = 0; i < data.Length; i++)
                {
                    data[i] += data[i] < 0 ? -0.1f : 0.1f;
                }
            }

            return tensor;
        }
    }
}
