using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NN.Eva.Losses;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class LossTests
    {
        private static readonly LossReduction[] Reductions = { LossReduction.Mean, LossReduction.Sum, LossReduction.SumPerExample };

        /// <summary>
        /// What a loss expects: the data of the tests depend on it
        /// </summary>
        public enum Targets
        {
            /// <summary>
            /// Values of the shape of the predicted ones: MSE, MAE, Huber
            /// </summary>
            Values,

            /// <summary>
            /// Probabilities of the class 1 for the logits
            /// </summary>
            Probabilities,

            /// <summary>
            /// Class indices for the logits
            /// </summary>
            ClassIndices,
        }

        /// <summary>
        /// All the losses with every reduction, what they expect and their kinks: d = 0 for MAE, |d| = δ
        /// for Huber. The kind and the kinks are named here, not recognized by the name of the loss
        /// </summary>
        private static IEnumerable<(Loss Loss, Targets Targets, bool KinkAtZero, float Delta)> Losses()
        {
            foreach (LossReduction reduction in Reductions)
            {
                yield return (Loss.MeanSquaredError(reduction), Targets.Values, false, 0);
                yield return (Loss.MeanAbsoluteError(reduction), Targets.Values, true, 0);
                yield return (Loss.Huber(reduction), Targets.Values, false, 1);
                yield return (Loss.Huber(0.5f, reduction), Targets.Values, false, 0.5f);
                yield return (Loss.BinaryCrossEntropyWithLogits(reduction), Targets.Probabilities, false, 0);
                yield return (Loss.CrossEntropy(reduction), Targets.ClassIndices, false, 0);
            }
        }

        private static IEnumerable<Loss> AllLosses()
        {
            return Losses().Select(item => item.Loss);
        }

        private static IEnumerable<TestCaseData> AllLossCases()
        {
            return Losses().Select(item => new TestCaseData(item.Loss, item.Targets, item.KinkAtZero, item.Delta).SetArgDisplayNames(item.Loss.ToString()));
        }

        private static IEnumerable<TestCaseData> TargetCases()
        {
            return Losses().Select(item => new TestCaseData(item.Loss, item.Targets).SetArgDisplayNames(item.Loss.ToString()));
        }

        [Test]
        public void Factory_NamesAndInstances()
        {
            Assert.That(AllLosses().Take(6).Select(loss => loss.ToString()), Is.EqualTo(new[]
            {
                "MeanSquaredError", "MeanAbsoluteError", "Huber", "Huber(0.5)", "BinaryCrossEntropyWithLogits", "CrossEntropy",
            }));
            Assert.That(Loss.CrossEntropy(LossReduction.Sum).ToString(), Is.EqualTo("CrossEntropy(Sum)"));
            Assert.That(Loss.Huber(0.5f, LossReduction.SumPerExample).ToString(), Is.EqualTo("Huber(0.5, SumPerExample)"));
            Assert.That(Loss.Huber(1, LossReduction.Sum).ToString(), Is.EqualTo("Huber(Sum)"));

            Assert.That(Loss.MeanSquaredError(), Is.SameAs(Loss.MeanSquaredError(LossReduction.Mean)));
            Assert.That(Loss.MeanAbsoluteError(), Is.SameAs(Loss.MeanAbsoluteError(LossReduction.Mean)));
            Assert.That(Loss.BinaryCrossEntropyWithLogits(), Is.SameAs(Loss.BinaryCrossEntropyWithLogits(LossReduction.Mean)));
            Assert.That(Loss.CrossEntropy(), Is.SameAs(Loss.CrossEntropy(LossReduction.Mean)));
            Assert.That(Loss.Huber(), Is.SameAs(Loss.Huber(1)));
            Loss huberSum = Loss.Huber(1, LossReduction.Sum);
            Assert.That(Loss.Huber(1, LossReduction.Sum), Is.SameAs(huberSum));
            Assert.That(Loss.Huber(LossReduction.Sum), Is.SameAs(huberSum));
            Assert.That(Loss.Huber(LossReduction.Mean), Is.SameAs(Loss.Huber()));
            Loss crossEntropySum = Loss.CrossEntropy(LossReduction.Sum);
            Assert.That(Loss.CrossEntropy(LossReduction.Sum), Is.SameAs(crossEntropySum));
            Assert.That(Loss.CrossEntropy(LossReduction.Sum), Is.Not.SameAs(Loss.CrossEntropy()));
        }

        [Test]
        public void Factory_WrongSettings_Throw()
        {
            foreach (float delta in new[] { 0, -1, float.NaN, float.PositiveInfinity })
            {
                Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.Huber(delta))!.ParamName, Is.EqualTo("delta"), $"δ = {delta}");
            }

            var wrong = (LossReduction)3;
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.MeanSquaredError(wrong))!.ParamName, Is.EqualTo("reduction"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.MeanAbsoluteError(wrong))!.ParamName, Is.EqualTo("reduction"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.Huber(2, wrong))!.ParamName, Is.EqualTo("reduction"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.Huber(wrong))!.ParamName, Is.EqualTo("reduction"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.BinaryCrossEntropyWithLogits(wrong))!.ParamName, Is.EqualTo("reduction"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => Loss.CrossEntropy((LossReduction)(-1)))!.ParamName, Is.EqualTo("reduction"));
        }

        // The values by hand: p = [1, 2, 3, 4], t = [0, 2, 5, 1], d = p − t = [1, 0, −2, 3]
        private static readonly float[] Predicted = { 1, 2, 3, 4 };
        private static readonly float[] TargetValues = { 0, 2, 5, 1 };

        private static IEnumerable<TestCaseData> HandCases()
        {
            // Σ d² = 1 + 0 + 4 + 9 = 14, the derivative 2d
            yield return Hand(Loss.MeanSquaredError, 14, new double[] { 2, 0, -4, 6 });
            // Σ |d| = 6, the derivative sign(d), 0 at d = 0
            yield return Hand(Loss.MeanAbsoluteError, 6, new double[] { 1, 0, -1, 1 });
            // δ = 1: ½·1, 0, 1·(2 − ½), 1·(3 − ½) = 4.5; the derivative d clamped to [−1, 1]
            yield return Hand(Loss.Huber, 4.5, new double[] { 1, 0, -1, 1 });
            // δ = 2: ½·1, 0, ½·4 at the threshold, 2·(3 − 1) = 6.5; the derivative d clamped to [−2, 2]
            yield return Hand(reduction => Loss.Huber(2, reduction), 6.5, new double[] { 1, 0, -2, 2 });
        }

        private static TestCaseData Hand(Func<LossReduction, Loss> create, double sum, double[] derivative)
        {
            return new TestCaseData(create, sum, derivative).SetArgDisplayNames(create(LossReduction.Mean).ToString());
        }

        [TestCaseSource(nameof(HandCases))]
        public void Elementwise_ValuesByHand_AllReductions(Func<LossReduction, Loss> create, double sum, double[] derivative)
        {
            // The batch of 2 examples of 2 elements: the mean divides by 4, the sum per example by 2
            var predicted = new Tensor(new Shape(2, 2), Predicted);
            var expected = new Tensor(new Shape(2, 2), TargetValues);
            var cases = new (Loss Loss, double Divisor)[]
            {
                (create(LossReduction.Mean), 4),
                (create(LossReduction.Sum), 1),
                (create(LossReduction.SumPerExample), 2),
            };

            foreach ((Loss reduced, double divisor) in cases)
            {
                float[] gradient = Gradient(reduced, predicted, expected, out double gradientValue);

                Assert.That(reduced.Value(predicted, expected), Is.EqualTo(sum / divisor).Within(1e-15), reduced.ToString());
                Assert.That(gradientValue, Is.EqualTo(sum / divisor).Within(1e-15), reduced.ToString());
                Assert.That(gradient, Is.EqualTo(derivative.Select(d => (float)(d / divisor)).ToArray()), reduced.ToString());
            }
        }

        [Test]
        public void BinaryCrossEntropy_ValuesByFormula()
        {
            // softplus(x) − x·t with softplus(x) = ln(1 + eˣ): ln 2, softplus(2), softplus(−1) + 1, softplus(3) − 1.5
            float[] logits = { 0, 2, -1, 3 };
            float[] targets = { 1, 0, 1, 0.5f };
            var predicted = new Tensor(new Shape(4, 1), logits);
            var expected = new Tensor(new Shape(4, 1), targets);
            double[] terms =
            {
                Math.Log(2),
                Math.Log(1 + Math.Exp(2)),
                Math.Log(1 + Math.Exp(-1)) + 1,
                Math.Log(1 + Math.Exp(3)) - 1.5,
            };

            float[] gradient = Gradient(Loss.BinaryCrossEntropyWithLogits(), predicted, expected, out double value);

            Assert.That(value, Is.EqualTo(terms.Sum() / 4).Within(1e-15));
            Assert.That(terms[0], Is.EqualTo(0.6931471805599453).Within(1e-15));
            for (int i = 0; i < 4; i++)
            {
                AssertClose(gradient[i], (Sigmoid(logits[i]) - targets[i]) / 4, $"gradient {i}");
            }
        }

        [Test]
        public void CrossEntropy_ValuesByHand_Rank2AndRank3()
        {
            // Row [1, 2, 3], class 2: ln(e + e² + e³) − 3 = ln(1 + e⁻¹ + e⁻²). Row [1, 1, 1], class 0: ln 3
            float[] logits = { 1, 2, 3, 1, 1, 1 };
            double first = Math.Log(1 + Math.Exp(-1) + Math.Exp(-2));
            double sum = first + Math.Log(3);
            Assert.That(first, Is.EqualTo(0.40760596444438).Within(1e-13));
            double total = Math.Exp(1) + Math.Exp(2) + Math.Exp(3);
            double[] derivative =
            {
                Math.Exp(1) / total, Math.Exp(2) / total, Math.Exp(3) / total - 1,
                1.0 / 3 - 1, 1.0 / 3, 1.0 / 3,
            };

            foreach ((Shape logitShape, Shape indexShape) in new[] { (new Shape(2, 3), new Shape(2)), (new Shape(1, 2, 3), new Shape(1, 2)) })
            {
                var predicted = new Tensor(logitShape, logits);
                var expected = new Tensor(indexShape, new float[] { 2, 0 });
                foreach ((LossReduction reduction, double divisor) in new[] { (LossReduction.Mean, 2.0), (LossReduction.Sum, 1.0), (LossReduction.SumPerExample, logitShape[0]) })
                {
                    Loss loss = Loss.CrossEntropy(reduction);
                    float[] gradient = Gradient(loss, predicted, expected, out double value);

                    string what = $"{loss} {logitShape}";
                    Assert.That(value, Is.EqualTo(sum / divisor).Within(1e-7 * sum), what);
                    Assert.That(loss.Value(predicted, expected), Is.EqualTo(value), what);
                    for (int i = 0; i < 6; i++)
                    {
                        AssertClose(gradient[i], derivative[i] / divisor, $"{what}, {i}");
                    }
                }
            }
        }

        [TestCaseSource(nameof(AllLossCases))]
        public void Gradient_ReturnsValue_Bitwise(Loss loss, Targets targets, bool kinkAtZero, float delta)
        {
            (Tensor predicted, Tensor expected) = Data(targets, kinkAtZero, delta, new Shape(3, 4, 5), seed: 7, awayFromKinks: false);
            var gradient = new Tensor(predicted.Shape);

            double value = loss.Value(predicted, expected);

            Assert.That(loss.Gradient(predicted, expected, gradient), Is.EqualTo(value));
            Assert.That(double.IsNaN(value) || double.IsInfinity(value), Is.False);
        }

        [TestCaseSource(nameof(AllLossCases))]
        public void GradientCheck_Passes(Loss loss, Targets targets, bool kinkAtZero, float delta)
        {
            foreach (Shape shape in new[] { new Shape(4, 6), new Shape(2, 3, 5) })
            {
                (Tensor predicted, Tensor expected) = Data(targets, kinkAtZero, delta, shape, seed: shape.Rank, awayFromKinks: true);

                GradientCheckResult result = new GradientChecker().CheckLoss(loss, predicted, expected);

                Assert.That(result.Passed, $"{loss} {shape}: {result}");
                Assert.That(result.Worst.Error, Is.LessThan(1e-3), $"{loss} {shape}: {result}");
                Assert.That(result.CheckedCount, Is.EqualTo(shape.ElementCount));
                Assert.That(result.Tensors.Single().Name, Is.EqualTo("predicted"));
            }
        }

        [Test]
        public void LargeDifferences_FiniteValue_OnlySquaredErrorGradientOverflows()
        {
            // d = p − t = 2·float.MaxValue: finite in double, the derivative 2d of the squared error is beyond float
            var predicted = new Tensor(new Shape(2, 1), new[] { float.MaxValue, -float.MaxValue });
            var expected = new Tensor(new Shape(2, 1), new[] { -float.MaxValue, float.MaxValue });

            float[] squared = Gradient(Loss.MeanSquaredError(), predicted, expected, out double squaredValue);
            Assert.That(IsFinite(squaredValue), Is.True, squaredValue.ToString(CultureInfo.InvariantCulture));
            Assert.That(squared, Is.EqualTo(new[] { float.PositiveInfinity, float.NegativeInfinity }));

            Assert.That(Gradient(Loss.MeanAbsoluteError(LossReduction.Sum), predicted, expected, out double absoluteValue), Is.EqualTo(new float[] { 1, -1 }));
            Assert.That(IsFinite(absoluteValue), Is.True);
            Assert.That(Gradient(Loss.Huber(0.5f, LossReduction.Sum), predicted, expected, out double huberValue), Is.EqualTo(new[] { 0.5f, -0.5f }));
            Assert.That(IsFinite(huberValue), Is.True);
        }

        [Test]
        public void LargeLogits_FiniteValueAndGradient()
        {
            // The plan asks for ±100; the limits of float as well
            float[] logits = { 100, -100, 100, -100, float.MaxValue, -float.MaxValue, 30, -30 };
            float[] targets = { 1, 1, 0, 0, 0, 1, 0.5f, 0.5f };
            var predicted = new Tensor(new Shape(8, 1), logits);
            var expected = new Tensor(new Shape(8, 1), targets);
            float[] gradient = Gradient(Loss.BinaryCrossEntropyWithLogits(LossReduction.Sum), predicted, expected, out double value);

            Assert.That(IsFinite(value), Is.True, value.ToString(CultureInfo.InvariantCulture));
            Assert.That(gradient.All(IsFinite), Is.True, string.Join(", ", gradient));
            Assert.That(Loss.BinaryCrossEntropyWithLogits(LossReduction.Sum).Value(predicted.Slice(1, 1), expected.Slice(1, 1)), Is.EqualTo(100));
            Assert.That(Loss.BinaryCrossEntropyWithLogits(LossReduction.Sum).Value(predicted.Slice(2, 1), expected.Slice(2, 1)), Is.EqualTo(100));
            Assert.That(gradient[0], Is.LessThan(0).And.GreaterThan(-1e-40), "σ(100) − 1 = −σ(−100)");
            Assert.That(gradient[1], Is.EqualTo(-1));
            Assert.That(gradient[2], Is.EqualTo(1));

            // Rows with ±100, ±float.MaxValue, the class at the largest and at the smallest logit
            var rows = new Tensor(new Shape(4, 3), new[] { 100, -100, 0, 100, -100, 0, float.MaxValue, -float.MaxValue, 0, float.MaxValue, -float.MaxValue, 0 });
            var classes = new Tensor(new Shape(4), new float[] { 0, 1, 0, 1 });
            float[] rowGradient = Gradient(Loss.CrossEntropy(LossReduction.Sum), rows, classes, out double rowValue);

            Assert.That(IsFinite(rowValue), Is.True, rowValue.ToString(CultureInfo.InvariantCulture));
            Assert.That(rowGradient.All(IsFinite), Is.True, string.Join(", ", rowGradient));
            Assert.That(Loss.CrossEntropy().Value(rows.Slice(1, 1), classes.Slice(1, 1)), Is.EqualTo(200));
            for (int row = 0; row < 4; row++)
            {
                Assert.That(rowGradient.Skip(row * 3).Take(3).Sum(v => (double)v), Is.EqualTo(0).Within(1e-7), $"row {row}");
            }
        }

        [Test]
        public void SmallLosses_KeepRelativeAccuracy()
        {
            // e⁻⁴⁰ ≈ 4·10⁻¹⁸ is below half the step of double at 1: ln(1 + r) would give 0, and 1 − σ the gradient 0
            double small = Math.Exp(-40);
            var logit = new Tensor(new Shape(1, 1), new float[] { 40 });
            var one = new Tensor(new Shape(1, 1), new float[] { 1 });
            float[] bceGradient = Gradient(Loss.BinaryCrossEntropyWithLogits(), logit, one, out double bce);
            Assert.That(bce, Is.EqualTo(small).Within(1e-12 * small));
            AssertClose(bceGradient[0], -small, "σ(40) − 1");

            var row = new Tensor(new Shape(1, 2), new float[] { 40, 0 });
            var first = new Tensor(new Shape(1), new float[] { 0 });
            float[] ceGradient = Gradient(Loss.CrossEntropy(), row, first, out double ce);
            AssertClose((float)ce, small, "ce");
            AssertClose(ceGradient[0], -small, "softmax₀ − 1");
            AssertClose(ceGradient[1], small, "softmax₁");

            // e⁻²⁰ ≈ 2·10⁻⁹: a sum in float would lose it
            var near = new Tensor(new Shape(1, 3), new float[] { 20, 0, 0 });
            AssertClose((float)Loss.CrossEntropy().Value(near, first), Math.Log(1 + 2 * Math.Exp(-20)), "ce of [20, 0, 0]");
        }

        [Test]
        public void CrossEntropy_MaskedClass_AndLongRow()
        {
            // −∞ is a masked class: probability 0 and the gradient 0
            var masked = new Tensor(new Shape(1, 3), new[] { 1, float.NegativeInfinity, 2 });
            var target = new Tensor(new Shape(1), new float[] { 2 });
            float[] gradient = Gradient(Loss.CrossEntropy(), masked, target, out double value);
            Assert.That(value, Is.EqualTo(Math.Log(1 + Math.Exp(-1))).Within(1e-7));
            Assert.That(gradient[1], Is.Zero);

            // The class at −∞ has the loss +∞; a row only of −∞ gives NaN, as in PyTorch
            Assert.That(Loss.CrossEntropy().Value(masked, new Tensor(new Shape(1), new float[] { 1 })), Is.EqualTo(double.PositiveInfinity));
            var allMasked = new Tensor(new Shape(1, 2), new[] { float.NegativeInfinity, float.NegativeInfinity });
            Assert.That(Loss.CrossEntropy().Value(allMasked, new Tensor(new Shape(1), new float[] { 0 })), Is.NaN);

            // 50 000 classes, the vocabulary of GPT-2: equal logits give ln 50 000
            var uniform = new Tensor(new Shape(2, 50_000));
            var indices = new Tensor(new Shape(2), new float[] { 0, 49_999 });
            Assert.That(Loss.CrossEntropy().Value(uniform, indices), Is.EqualTo(Math.Log(50_000)).Within(1e-12));

            // 100 000 exponents e⁻²⁰ ≈ 2·10⁻⁹ add up to r ≈ 2·10⁻⁴: in float each addition would round by up to 0.4%
            const int count = 100_000;
            var logits = new Tensor(new Shape(1, count + 1));
            logits.Data.Slice(1).Fill(-20);
            var first = new Tensor(new Shape(1), new float[] { 0 });
            double rest = count * (double)(float)Math.Exp(-20f);
            float[] gradient0 = Gradient(Loss.CrossEntropy(), logits, first, out double longValue);
            Assert.That(longValue, Is.EqualTo(Math.Log(1 + rest)).Within(1e-7 * rest));
            AssertClose(gradient0[0], -rest / (1 + rest), "softmax₀ − 1");
        }

        [TestCaseSource(nameof(TargetCases))]
        public void NaN_GivesNaN(Loss loss, Targets targets)
        {
            bool classes = targets == Targets.ClassIndices;
            var predicted = new Tensor(new Shape(2, 2), new[] { float.NaN, 0.5f, 1, -1 });
            var expected = classes ? new Tensor(new Shape(2), new float[] { 1, 0 }) : new Tensor(new Shape(2, 2), new float[] { 1, 0, 1, 0 });

            float[] gradient = Gradient(loss, predicted, expected, out double value);

            Assert.That(value, Is.NaN);
            Assert.That(gradient[0], Is.NaN);
            Assert.That(float.IsNaN(gradient[1]), Is.EqualTo(classes), "the row of NaN for the cross-entropy, the element otherwise");
            Assert.That(gradient.Skip(2).All(IsFinite), Is.True);
        }

        [Test]
        public void CrossEntropy_WrongIndex_Throws_BeforeWriting()
        {
            var predicted = new Tensor(new Shape(2, 3));
            var gradient = new Tensor(predicted.Shape);
            gradient.Fill(7);
            var cases = new[] { (1.5f, "1.5"), (3.5f, "3.5"), (-1f, "-1"), (3f, "3"), (float.NaN, "NaN"), (float.PositiveInfinity, "Infinity") };
            foreach ((float index, string text) in cases)
            {
                var expected = new Tensor(new Shape(2), new[] { 0, index });

                Assert.That(() => Loss.CrossEntropy().Value(predicted, expected), Throws.ArgumentException
                    .With.Message.StartsWith($"The class index of CrossEntropy at [1] is {text}; it must be a whole number from 0 to 2.")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("expected"));
                Assert.That(() => Loss.CrossEntropy().Gradient(predicted, expected, gradient), Throws.ArgumentException);
            }

            Assert.That(gradient.ToArray(), Is.All.EqualTo(7));
        }

        [Test]
        public void WrongArguments_Throw()
        {
            Loss loss = Loss.MeanSquaredError();
            var predicted = new Tensor(new Shape(2, 3));
            var expected = new Tensor(new Shape(2, 3));
            var gradient = new Tensor(new Shape(2, 3));

            Assert.That(Assert.Throws<ArgumentNullException>(() => loss.Value(null!, expected))!.ParamName, Is.EqualTo("predicted"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => loss.Value(predicted, null!))!.ParamName, Is.EqualTo("expected"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => loss.Gradient(null!, expected, gradient))!.ParamName, Is.EqualTo("predicted"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => loss.Gradient(predicted, expected, null!))!.ParamName, Is.EqualTo("gradient"));

            Assert.That(() => loss.Value(predicted, new Tensor(new Shape(3, 2))), Throws.ArgumentException
                .With.Message.StartsWith("The expected values of MeanSquaredError must have the shape of the predicted ones [2, 3]; it is [3, 2].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("expected"));
            Assert.That(() => loss.Gradient(predicted, expected, new Tensor(new Shape(6))), Throws.ArgumentException
                .With.Message.StartsWith("The gradient of MeanSquaredError must have the shape of the predicted values [2, 3]; it is [6].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("gradient"));
            Assert.That(() => loss.Gradient(predicted, expected, predicted), Throws.ArgumentException
                .With.Message.StartsWith("In MeanSquaredError, the gradient overlaps the predicted values")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("gradient"));
            Assert.That(() => loss.Gradient(predicted, expected, expected), Throws.ArgumentException
                .With.Message.StartsWith("In MeanSquaredError, the gradient overlaps the expected values"));

            // The predicted and the expected values are only read: they may be one tensor
            Assert.That(loss.Value(predicted, predicted), Is.Zero);

            Loss crossEntropy = Loss.CrossEntropy();
            Assert.That(() => crossEntropy.Value(new Tensor(new Shape(2, 3)), new Tensor(new Shape(2, 3))), Throws.ArgumentException
                .With.Message.StartsWith("CrossEntropy expects the logits [batch, ..., classes] and the class indices of their shape without the last dimension: for the logits [2, 3] the indices are [2]; the indices are [2, 3].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("expected"));
            Assert.That(() => crossEntropy.Value(new Tensor(new Shape(2, 4, 3)), new Tensor(new Shape(2, 3))), Throws.ArgumentException
                .With.Message.Contains("for the logits [2, 4, 3] the indices are [2, 4]"));
            Assert.That(() => crossEntropy.Value(new Tensor(new Shape(6)), new Tensor(new Shape(6))), Throws.ArgumentException
                .With.Message.Contains("the logits must have a dimension of the classes after the batch"));
        }

        [Test]
        public void PartialBatch_Views()
        {
            // The last batch of an epoch: the views of the first rows of the tensors of the pass
            var predicted = new Tensor(new Shape(3, 2), new float[] { 1, 2, 3, 4, 5, 6 });
            var expected = new Tensor(new Shape(3, 2));
            var gradient = new Tensor(new Shape(3, 2));
            gradient.Fill(9);

            double value = Loss.MeanSquaredError().Gradient(predicted.Slice(0, 2), expected.Slice(0, 2), gradient.Slice(0, 2));

            Assert.That(value, Is.EqualTo((1 + 4 + 9 + 16) / 4.0));
            Assert.That(gradient.ToArray(), Is.EqualTo(new float[] { 0.5f, 1, 1.5f, 2, 9, 9 }));
        }

#if NET
        [Test]
        public void ValueAndGradient_AllocateNothing()
        {
            Loss[] losses = AllLosses().ToArray();
            var data = Losses().Select(item => Data(item.Targets, item.KinkAtZero, item.Delta, new Shape(8, 16), seed: 3, awayFromKinks: false)).ToArray();
            var gradient = new Tensor(new Shape(8, 16));
            for (int index = 0; index < losses.Length; index++)
            {
                // The methods are compiled before the measurement
                losses[index].Value(data[index].Predicted, data[index].Expected);
                losses[index].Gradient(data[index].Predicted, data[index].Expected, gradient);
            }

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int index = 0; index < losses.Length; index++)
            {
                losses[index].Value(data[index].Predicted, data[index].Expected);
                losses[index].Gradient(data[index].Predicted, data[index].Expected, gradient);
            }

            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }
#endif

        /// <summary>
        /// The predicted values and the targets of a loss: the logits and the class indices, the logits and
        /// the probabilities, or values of N(0, 2²) and their differences d with the targets. Away from kinks:
        /// |d| ≥ 0.1 for a kink at zero, ||d| − δ| ≥ 0.1 for δ &gt; 0
        /// </summary>
        private static (Tensor Predicted, Tensor Expected) Data(Targets targets, bool kinkAtZero, float delta, Shape shape, long seed, bool awayFromKinks)
        {
            var random = new RandomGenerator(seed);
            var predicted = new Tensor(shape);
            random.FillNormal(predicted.Data, 0, 2);
            if (targets == Targets.ClassIndices)
            {
                int classes = shape[shape.Rank - 1];
                var indices = new Tensor(new Shape(shape.Dimensions.Slice(0, shape.Rank - 1).ToArray()));
                for (int i = 0; i < indices.ElementCount; i++)
                {
                    indices.Data[i] = random.NextInt(0, classes);
                }

                return (predicted, indices);
            }

            var expected = new Tensor(shape);
            if (targets == Targets.Probabilities)
            {
                random.FillUniform(expected.Data, 0, 1);
                expected.Data[0] = 0;
                expected.Data[1] = 1;
                return (predicted, expected);
            }

            for (int i = 0; i < shape.ElementCount; i++)
            {
                float difference = random.NextFloat() * 3 - 1.5f;
                if (awayFromKinks && kinkAtZero)
                {
                    difference += difference < 0 ? -0.1f : 0.1f;
                }

                if (awayFromKinks && delta > 0)
                {
                    if (Math.Abs(Math.Abs(difference) - delta) < 0.1f)
                    {
                        difference += difference < 0 ? -0.25f : 0.25f;
                    }
                }

                expected.Data[i] = predicted.Data[i] - difference;
            }

            return (predicted, expected);
        }

        private static float[] Gradient(Loss loss, Tensor predicted, Tensor expected, out double value)
        {
            var gradient = new Tensor(predicted.Shape);
            gradient.Fill(float.NaN);
            value = loss.Gradient(predicted, expected, gradient);
            return gradient.ToArray();
        }

        private static double Sigmoid(double x)
        {
            return 1 / (1 + Math.Exp(-x));
        }

        private static bool IsFinite(double value)
        {
            return !double.IsNaN(value) && !double.IsInfinity(value);
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        /// <summary>
        /// |actual − expected| ≤ 1e-6·|expected|: about eight steps of float
        /// </summary>
        private static void AssertClose(float actual, double expected, string what)
        {
            Assert.That((double)actual, Is.EqualTo(expected).Within(1e-6 * Math.Abs(expected)), what);
        }
    }
}
