using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Layers;
using NN.Eva.Losses;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class GradientCheckerTests
    {
        [Test]
        public void Dense_Rank2_Passes()
        {
            Dense dense = CreateDense(3, 5);
            Tensor input = Normal(new Shape(4, 5), 1);

            GradientCheckResult result = new GradientChecker().CheckLayer(dense, new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(20 + 15 + 3));
            Assert.That(result.Tensors.Select(tensor => tensor.Name), Is.EqualTo(new[] { "input 0", "parameter 0 (weights)", "parameter 1 (bias)" }));
            Assert.That(result.Tensors.Select(tensor => tensor.CheckedCount), Is.EqualTo(new[] { 20, 15, 3 }));
            Assert.That(result.Worst.Error, Is.LessThan(1e-4), result.ToString());
            Assert.That(result.Violations, Is.Empty);
            Assert.That(result.ToString(), Does.StartWith("Passed: the error "));
        }

        [Test]
        public void Dense_Rank3_Passes()
        {
            Dense dense = CreateDense(4, 6);
            Tensor input = Normal(new Shape(2, 3, 6), 2);

            GradientCheckResult result = new GradientChecker().CheckLayer(dense, new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(36 + 24 + 4));
        }

        [Test]
        public void Dense_Wide_PassesWithMargin()
        {
            // The noise of the numeric gradient grows with the width; the error of the norm averages it
            Dense dense = CreateDense(256, 256);
            Tensor input = Normal(new Shape(4, 256), 3);

            GradientCheckResult result = new GradientChecker().CheckLayer(dense, new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Worst.Error, Is.LessThan(1e-3), result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(100 + 100 + 100));
        }

        [Test]
        public void Dense_InputsAndParametersRestored_GradientUntouched()
        {
            Dense dense = CreateDense(3, 5);
            Tensor input = Normal(new Shape(4, 5), 1);
            float[] inputBefore = input.ToArray();
            float[] weightsBefore = dense.Weights.Value.ToArray();
            float[] biasBefore = dense.Bias.Value.ToArray();

            new GradientChecker().CheckLayer(dense, new[] { input });

            Assert.That(input.ToArray(), Is.EqualTo(inputBefore));
            Assert.That(dense.Weights.Value.ToArray(), Is.EqualTo(weightsBefore));
            Assert.That(dense.Bias.Value.ToArray(), Is.EqualTo(biasBefore));
            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.All.Zero);
        }

        [Test]
        public void Dense_FrozenParameter_StillChecked()
        {
            Dense dense = CreateDense(3, 5);
            dense.Weights.Frozen = true;

            GradientCheckResult result = new GradientChecker().CheckLayer(dense, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(20 + 15 + 3));
        }

        [Test]
        public void SameSeed_SameResult_OtherSeed_OtherResult()
        {
            Dense dense = CreateDense(3, 5);
            Tensor input = Normal(new Shape(4, 5), 1);

            GradientCheckResult first = new GradientChecker { Seed = 7 }.CheckLayer(dense, new[] { input });
            GradientCheckResult second = new GradientChecker { Seed = 7 }.CheckLayer(dense, new[] { input });
            GradientCheckResult other = new GradientChecker { Seed = 8 }.CheckLayer(dense, new[] { input });

            Assert.That(second.ToString(), Is.EqualTo(first.ToString()));
            Assert.That(other.Worst.WorstAnalytic, Is.Not.EqualTo(first.Worst.WorstAnalytic));
        }

        [TestCase(BrokenDense.Fault.ScaledInputGradient, "input 0")]
        [TestCase(BrokenDense.Fault.ScaledWeightGradient, "parameter 0 (weights)")]
        [TestCase(BrokenDense.Fault.NoBiasGradient, "parameter 1 (bias)")]
        [TestCase(BrokenDense.Fault.AccumulatedInputGradient, "input 0")]
        public void BrokenLayer_Fails_NamesTensor(BrokenDense.Fault fault, string tensor)
        {
            var layer = new BrokenDense(CreateDense(3, 5), fault);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Passed, Is.False, result.ToString());
            Assert.That(result.Worst.Name, Is.EqualTo(tensor), result.ToString());
            Assert.That(result.ToString(), Does.StartWith("Failed: the error ").And.Contain(" > 0.01 at " + tensor + " ("));
        }

        [Test]
        public void AccumulatedInputGradient_Violation()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.AccumulatedInputGradient);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Violations, Is.EqualTo(new[] { "The gradient by input 0 is NaN at [0, 0]: Backward must overwrite each element." }));
            Assert.That(result.Worst.Error, Is.EqualTo(double.PositiveInfinity));
        }

        [Test]
        public void OverwrittenParameterGradients_Violation()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.OverwrittenParameterGradients);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            // The values are right: only the second backward pass, with filled buffers, shows the error
            Assert.That(result.Passed, Is.False);
            Assert.That(result.Worst.Error, Is.LessThan(1e-4));
            Assert.That(result.Violations, Has.Count.EqualTo(2));
            Assert.That(result.Violations[0], Does.StartWith("Backward does not add to the gradient of parameter 0 (weights): with "));
            Assert.That(result.Violations[1], Does.StartWith("Backward does not add to the gradient of parameter 1 (bias): with "));
            Assert.That(result.ToString(), Does.Contain(". Backward does not add to the gradient of parameter 0 (weights)"));
        }

        [Test]
        public void BrokenLayer_ReportsWorstElement()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.ScaledInputGradient);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Worst.WorstIndex, Has.Count.EqualTo(2));
            Assert.That(result.Worst.WorstIndex, Is.Not.InstanceOf<int[]>());
            Assert.That(result.Worst.WorstIndex[0], Is.InRange(0, 3));
            Assert.That(result.Worst.WorstIndex[1], Is.InRange(0, 4));
            Assert.That(result.Worst.WorstAnalytic, Is.EqualTo(1.5 * result.Worst.WorstNumeric).Within(0.1).Percent);
            Assert.That(result.Worst.Error, Is.EqualTo(1.0 / 3).Within(1e-3));
            Assert.That(result.Tensors[1].Error, Is.LessThan(1e-4));
            Assert.That(result.Worst.ToString(), Does.StartWith("input 0: the error 0.333 (20 elements), the worst element ["));
        }

        [Test]
        public void SmallError_CaughtByTighterTolerance()
        {
            // An error of 0.5% passes the default tolerance 1e-2 but not 1e-3
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.SlightlyScaledInputGradient);
            Tensor[] inputs = { Normal(new Shape(4, 5), 1) };

            Assert.That(new GradientChecker().CheckLayer(layer, inputs).Passed, Is.True);
            Assert.That(new GradientChecker { Tolerance = 1e-3 }.CheckLayer(layer, inputs).Passed, Is.False);
        }

        [Test]
        public void SmallGradients_CheckedRelatively()
        {
            // Gradients of 1e-4, as of a mean over a large batch: an error of 5% is caught
            Tensor[] inputs = { Normal(new Shape(4, 8), 9) };

            GradientCheckResult right = new GradientChecker().CheckLayer(new Scale(1e-4f, 1), inputs);
            GradientCheckResult wrong = new GradientChecker().CheckLayer(new Scale(1e-4f, 1.05f), inputs);

            Assert.That(right.Passed, right.ToString());
            Assert.That(wrong.Passed, Is.False, wrong.ToString());
            Assert.That(wrong.Worst.Error, Is.EqualTo(0.05 / 1.05).Within(1e-3));
        }

        [Test]
        public void NonlinearLayer_CorrectDerivative_Passes()
        {
            GradientCheckResult result = new GradientChecker().CheckLayer(new Square(correct: true), new[] { Normal(new Shape(3, 4), 4) });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(12));
        }

        [Test]
        public void NonlinearLayer_WrongDerivative_Fails()
        {
            GradientCheckResult result = new GradientChecker().CheckLayer(new Square(correct: false), new[] { Normal(new Shape(3, 4), 4) });

            Assert.That(result.Passed, Is.False);
            Assert.That(result.Worst.Error, Is.EqualTo(0.5).Within(1e-2), result.ToString());
        }

        [Test]
        public void TwoInputs_BothChecked()
        {
            Tensor[] inputs = { Normal(new Shape(2, 3), 5), Normal(new Shape(2, 3), 6) };

            GradientCheckResult result = new GradientChecker().CheckLayer(new Product(swapGradients: false), inputs);

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Tensors.Select(tensor => tensor.Name), Is.EqualTo(new[] { "input 0", "input 1" }));
            Assert.That(result.CheckedCount, Is.EqualTo(12));

            GradientCheckResult broken = new GradientChecker().CheckLayer(new Product(swapGradients: true), inputs);
            Assert.That(broken.Passed, Is.False);
        }

        [Test]
        public void OverlappingInputs_Throw()
        {
            Tensor input = Normal(new Shape(2, 3), 5);
            var buffer = new Tensor(new Shape(4, 3));

            Assert.That(() => new GradientChecker().CheckLayer(new Product(false), new[] { input, input }), Throws.ArgumentException
                .With.Message.StartsWith("Inputs 0 and 1 overlap:").And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(() => new GradientChecker().CheckLayer(new Product(false), new[] { buffer.Slice(0, 2), buffer.Slice(1, 2) }),
                Throws.ArgumentException.With.Message.StartsWith("Inputs 0 and 1 overlap:"));
        }

        [Test]
        public void SharedParameter_OneBufferCheckedOnce()
        {
            // y = w ⊙ x + w ⊙ x with w listed twice: as in a pass, both entries get one buffer, and the gradient is the sum
            var layer = new TwiceShared();

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(2, 3), 10) });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Tensors.Select(tensor => tensor.Name), Is.EqualTo(new[] { "input 0", "parameter 0 (w)" }));
            Assert.That(result.CheckedCount, Is.EqualTo(6 + 3));
        }

        [Test]
        public void RandomLayer_SameMaskInEachPass_Passes()
        {
            GradientCheckResult result = new GradientChecker().CheckLayer(new RandomMask(), new[] { Normal(new Shape(4, 8), 7) });

            Assert.That(result.Passed, result.ToString());
        }

        [TestCase(PassMode.Training)]
        [TestCase(PassMode.Inference)]
        public void Mode_PassedToLayer(PassMode mode)
        {
            var layer = new RandomMask();

            GradientCheckResult result = new GradientChecker { Mode = mode }.CheckLayer(layer, new[] { Normal(new Shape(4, 8), 7) });

            Assert.That(result.Passed, result.ToString());
            Assert.That(layer.LastMode, Is.EqualTo(mode));
        }

        [Test]
        public void NotTrainableParameter_NoBuffer_NotChecked()
        {
            var layer = new BufferScale();

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(2, 3), 8) });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(6));
        }

        [Test]
        public void NotFiniteGradient_InfiniteError()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.NaNWeightGradient);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Passed, Is.False);
            Assert.That(result.Worst.Error, Is.EqualTo(double.PositiveInfinity));
            Assert.That(result.Worst.Name, Is.EqualTo("parameter 0 (weights)"));
            Assert.That(result.Worst.WorstIndex, Is.EqualTo(new[] { 0, 1 }));
        }

        [Test]
        public void LargeInputs_DividesByRealStep()
        {
            // Near 30000 the spacing of float is 2⁻⁹: x ± 0.01 rounds to a step of 0.01953125, not 0.02.
            // Divided by 0.02 the numeric gradient would be 2.3% smaller
            var input = new Tensor(new Shape(2, 3));
            input.Fill(30000);

            GradientCheckResult result = new GradientChecker().CheckLayer(new Scale(1, 1), new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Worst.Error, Is.LessThan(1e-6), result.ToString());
        }

        [Test]
        public void ElementNotChangedByStep_Throws_Restored()
        {
            // Near 600000 the spacing of float is 0.0625: x ± 0.01 rounds back to x
            Tensor input = Normal(new Shape(2, 3), 11);
            input[1, 2] = 600000;
            float[] before = input.ToArray();

            Assert.That(() => new GradientChecker().CheckLayer(new Scale(1, 1), new[] { input }), Throws.ArgumentException
                .With.Message.StartsWith("input 0 [1, 2] = 600000 does not change by the step 0.01 in float:")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(input.ToArray(), Is.EqualTo(before));
        }

        [Test]
        public void LayerThrows_InputsRestored()
        {
            Tensor input = Normal(new Shape(2, 3), 12);
            float[] before = input.ToArray();
            var layer = new ThrowingLayer(throwOnForward: 4);

            Assert.That(() => new GradientChecker().CheckLayer(layer, new[] { input }), Throws.InvalidOperationException);
            Assert.That(input.ToArray(), Is.EqualTo(before));
        }

        [Test]
        public void Sample_DistinctElementsFromWholeTensor_ZeroMeanG()
        {
            var layer = new Recording();
            Tensor input = Normal(new Shape(10, 20), 13);

            GradientCheckResult result = new GradientChecker { MaxElementsPerTensor = 100 }.CheckLayer(layer, new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(100));
            Assert.That(layer.Changed, Has.Count.EqualTo(100));
            Assert.That(layer.Changed.Count(index => index < 100), Is.InRange(30, 70));
            Assert.That(layer.OutputGradient.Min(), Is.Negative);
            Assert.That(layer.OutputGradient.Max(), Is.Positive);
            Assert.That(Math.Abs(layer.OutputGradient.Average()), Is.LessThan(0.15));
        }

        [Test]
        public void OutputNotWritten_Violation()
        {
            GradientCheckResult result = new GradientChecker().CheckLayer(new Lazy(changeInput: false), new[] { Normal(new Shape(2, 3), 14) });

            Assert.That(result.Passed, Is.False);
            Assert.That(result.Violations, Does.Contain("The output of Forward is NaN at [1, 2]: an element is not written, or it overflows."));
        }

        [Test]
        public void BackwardChangesInput_Violation()
        {
            GradientCheckResult result = new GradientChecker().CheckLayer(new Lazy(changeInput: true), new[] { Normal(new Shape(2, 3), 14) });

            Assert.That(result.Violations, Does.Contain("Backward changed input 0: the layer may change only the tensors that it writes."));
        }

        [Test]
        public void CheckLayer_WrongArguments_Throws()
        {
            var checker = new GradientChecker();
            Dense dense = CreateDense(3, 5);

            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLayer(null!, new[] { new Tensor(new Shape(1, 5)) }))!.ParamName,
                Is.EqualTo("layer"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLayer(dense, null!))!.ParamName, Is.EqualTo("inputs"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLayer(dense, new Tensor[] { null! }))!.ParamName, Is.EqualTo("inputs"));
            Assert.That(() => checker.CheckLayer(dense, Array.Empty<Tensor>()), Throws.ArgumentException
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(() => checker.CheckLayer(dense, new[] { new Tensor(Shape.Scalar) }), Throws.ArgumentException
                .With.Message.StartsWith("Input 0 [] must have the batch as the first dimension."));
            Assert.That(() => checker.CheckLayer(dense, new[] { new Tensor(new Shape(5)) }), Throws.ArgumentException
                .With.Message.StartsWith("Dense(3) expects an example with the inputs as the last dimension; the example is a number []."));
            Assert.That(() => checker.CheckLayer(new Product(false), new[] { new Tensor(new Shape(2, 3)), new Tensor(new Shape(3, 3)) }),
                Throws.ArgumentException.With.Message.StartsWith("Input 1 [3, 3] has a batch of 3, input 0 — of 2."));
            Assert.That(() => checker.CheckLayer(dense, new[] { new Tensor(new Shape(2, 4)) }), Throws.ArgumentException
                .With.Message.Contains("Dense(3)"));
        }

        [Test]
        public void Options_Defaults_And_WrongValues_Throw()
        {
            var checker = new GradientChecker();

            Assert.That(checker.Step, Is.EqualTo(1e-2f));
            Assert.That(checker.Tolerance, Is.EqualTo(1e-2));
            Assert.That(checker.MinimumMagnitude, Is.EqualTo(1e-6));
            Assert.That(checker.MaxElementsPerTensor, Is.EqualTo(100));
            Assert.That(checker.Mode, Is.EqualTo(PassMode.Training));
            Assert.That(checker.Seed, Is.Zero);

            Assert.That(() => checker.Step = 0, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Step = float.NaN, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Step = float.PositiveInfinity, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Tolerance = -1, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Tolerance = double.NaN, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Tolerance = double.PositiveInfinity, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.MinimumMagnitude = 0, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.MinimumMagnitude = double.NaN, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.MinimumMagnitude = double.PositiveInfinity, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.MaxElementsPerTensor = 0, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Mode = (PassMode)5, Throws.TypeOf<ArgumentOutOfRangeException>());
        }

        [Test]
        public void Options_OtherStepAndMagnitude_DensePasses()
        {
            var checker = new GradientChecker { Step = 1e-3f, MinimumMagnitude = 1e-1, Tolerance = 5e-3 };

            GradientCheckResult result = checker.CheckLayer(CreateDense(3, 5), new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(checker.Step, Is.EqualTo(1e-3f));
            Assert.That(checker.MinimumMagnitude, Is.EqualTo(1e-1));
            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Tolerance, Is.EqualTo(5e-3));
        }

        [Test]
        public void CheckLoss_CorrectLoss_Passes_ValuesRestored()
        {
            Tensor predicted = Normal(new Shape(4, 3), 1);
            Tensor expected = Normal(new Shape(4, 3), 2);
            float[] before = predicted.ToArray();

            GradientCheckResult result = new GradientChecker().CheckLoss(new BrokenLoss(BrokenLoss.Fault.None), predicted, expected);

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.Violations, Is.Empty);
            Assert.That(result.Tensors.Select(tensor => tensor.Name), Is.EqualTo(new[] { "predicted" }));
            Assert.That(result.Worst.Error, Is.LessThan(1e-4));
            Assert.That(predicted.ToArray(), Is.EqualTo(before));
        }

        [Test]
        public void CheckLoss_ValueRoundedDifferently_Passes()
        {
            // Gradient may sum in another order: 10⁻¹² of difference is not a violation, 10⁻⁶ is (BrokenContract)
            GradientCheckResult result = new GradientChecker().CheckLoss(
                new BrokenLoss(BrokenLoss.Fault.RoundedValue), Normal(new Shape(4, 3), 1), Normal(new Shape(4, 3), 2));

            Assert.That(result.Passed, result.ToString());
        }

        [TestCase(BrokenLoss.Fault.HalfGradient)]
        [TestCase(BrokenLoss.Fault.WrongSign)]
        [TestCase(BrokenLoss.Fault.WrongElement)]
        public void CheckLoss_WrongGradient_Fails(BrokenLoss.Fault fault)
        {
            GradientCheckResult result = new GradientChecker().CheckLoss(new BrokenLoss(fault), Normal(new Shape(4, 3), 1), Normal(new Shape(4, 3), 2));

            Assert.That(result.Passed, Is.False);
            Assert.That(result.Worst.Error, Is.GreaterThan(0.1), result.ToString());
            Assert.That(result.Violations, Is.Empty);
        }

        [TestCase(BrokenLoss.Fault.GradientNotWritten, "The gradient is NaN at [0, 1]: Gradient must overwrite each element.")]
        [TestCase(BrokenLoss.Fault.GradientAccumulated, "The gradient is NaN at [0, 0]: Gradient must overwrite each element.")]
        [TestCase(BrokenLoss.Fault.OtherValue, "Gradient returns")]
        [TestCase(BrokenLoss.Fault.SlightlyOtherValue, "Gradient returns")]
        [TestCase(BrokenLoss.Fault.ChangesPredicted, "Gradient changed the predicted values: a loss may change only the gradient.")]
        [TestCase(BrokenLoss.Fault.ChangesExpected, "Value changed the expected values: a loss may change only the gradient.")]
        [TestCase(BrokenLoss.Fault.InfiniteValue, "The value of the loss is Infinity: it must be finite for the check.")]
        [TestCase(BrokenLoss.Fault.NaNValue, "The value of the loss is NaN: it must be finite for the check.")]
        public void CheckLoss_BrokenContract_Violation(BrokenLoss.Fault fault, string violation)
        {
            GradientCheckResult result = new GradientChecker().CheckLoss(new BrokenLoss(fault), Normal(new Shape(4, 3), 1), Normal(new Shape(4, 3), 2));

            Assert.That(result.Passed, Is.False);
            Assert.That(result.Violations, Has.Some.StartsWith(violation), string.Join(Environment.NewLine, result.Violations));
        }

        [Test]
        public void CheckLoss_Sample_And_Seed()
        {
            Tensor predicted = Normal(new Shape(20, 30), 1);
            Tensor expected = Normal(new Shape(20, 30), 2);
            var loss = new BrokenLoss(BrokenLoss.Fault.None);

            GradientCheckResult first = new GradientChecker { MaxElementsPerTensor = 50, Seed = 3 }.CheckLoss(loss, predicted, expected);
            GradientCheckResult second = new GradientChecker { MaxElementsPerTensor = 50, Seed = 3 }.CheckLoss(loss, predicted, expected);

            Assert.That(first.CheckedCount, Is.EqualTo(50));
            Assert.That(first.Passed, first.ToString());
            Assert.That(second.Worst.Error, Is.EqualTo(first.Worst.Error));
            Assert.That(second.Worst.WorstIndex, Is.EqualTo(first.Worst.WorstIndex));
        }

        [Test]
        public void CheckLoss_LossThrows_PredictedRestored()
        {
            Tensor predicted = Normal(new Shape(2, 3), 1);
            float[] before = predicted.ToArray();

            Assert.That(
                () => new GradientChecker().CheckLoss(new BrokenLoss(BrokenLoss.Fault.ThrowsInCheck), predicted, Normal(new Shape(2, 3), 2)),
                Throws.InvalidOperationException);
            Assert.That(predicted.ToArray(), Is.EqualTo(before));
        }

        [Test]
        public void CheckLoss_WrongArguments_Throw()
        {
            var checker = new GradientChecker();
            var loss = new BrokenLoss(BrokenLoss.Fault.None);
            var tensor = new Tensor(new Shape(2, 3));

            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLoss(null!, tensor, new Tensor(new Shape(2, 3))))!.ParamName, Is.EqualTo("loss"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLoss(loss, null!, tensor))!.ParamName, Is.EqualTo("predicted"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => checker.CheckLoss(loss, tensor, null!))!.ParamName, Is.EqualTo("expected"));
            Assert.That(() => checker.CheckLoss(loss, tensor, tensor), Throws.ArgumentException
                .With.Message.StartsWith("The expected values overlap the predicted ones")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("expected"));

            var large = new Tensor(new Shape(1, 1), new float[] { 1e6f });
            Assert.That(() => checker.CheckLoss(loss, large, new Tensor(new Shape(1, 1))), Throws.ArgumentException
                .With.Message.StartsWith("predicted [0, 0] = 1000000 does not change by the step")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("predicted"));
        }

        private static Dense CreateDense(int units, int inputs)
        {
            var dense = new Dense(units, biasInitializer: Initializer.Normal(0, 1));
            dense.Build(new[] { new Shape(inputs) });
            var random = new RandomGenerator(units * 100 + inputs);
            foreach (Parameter parameter in dense.Parameters)
            {
                parameter.Initialize(random);
            }

            return dense;
        }

        private static Tensor Normal(Shape shape, long seed)
        {
            var tensor = new Tensor(shape);
            new RandomGenerator(seed).FillNormal(tensor.Data, 0, 1);
            return tensor;
        }

        /// <summary>
        /// Dense with a deliberate error in the backward pass
        /// </summary>
        public sealed class BrokenDense : ILayer
        {
            private readonly Dense _dense;
            private readonly Fault _fault;

            public BrokenDense(Dense dense, Fault fault)
            {
                _dense = dense;
                _fault = fault;
            }

            public enum Fault
            {
                ScaledInputGradient,
                SlightlyScaledInputGradient,
                ScaledWeightGradient,
                NoBiasGradient,
                AccumulatedInputGradient,
                OverwrittenParameterGradients,
                NaNWeightGradient,
            }

            public IReadOnlyList<Parameter> Parameters => _dense.Parameters;

            public Shape Build(IReadOnlyList<Shape> inputShapes) => _dense.Build(inputShapes);

            public LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize) => _dense.CreateState(inputShapes, batchSize);

            public void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                _dense.Forward(inputs, output, state, context);
            }

            public void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                Tensor? inputGradient = inputGradients[0];
                Tensor weights = parameterGradients[0]!;
                Tensor bias = parameterGradients[1]!;
                switch (_fault)
                {
                    case Fault.NoBiasGradient:
                        _dense.Backward(inputs, output, outputGradient, inputGradients, new[] { weights, null }, state, context);
                        return;
                    case Fault.AccumulatedInputGradient when inputGradient != null:
                        var own = new Tensor(inputGradient.Shape);
                        _dense.Backward(inputs, output, outputGradient, new[] { own }, parameterGradients, state, context);
                        Add(inputGradient, own);
                        return;
                    case Fault.OverwrittenParameterGradients:
                        var ownWeights = new Tensor(weights.Shape);
                        var ownBias = new Tensor(bias.Shape);
                        _dense.Backward(inputs, output, outputGradient, inputGradients, new[] { ownWeights, ownBias }, state, context);
                        ownWeights.CopyTo(weights);
                        ownBias.CopyTo(bias);
                        return;
                }

                _dense.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, state, context);
                switch (_fault)
                {
                    case Fault.ScaledInputGradient when inputGradient != null:
                        Multiply(inputGradient, 1.5f);
                        break;
                    case Fault.SlightlyScaledInputGradient when inputGradient != null:
                        Multiply(inputGradient, 1.005f);
                        break;
                    case Fault.ScaledWeightGradient:
                        Multiply(weights, 1.5f);
                        break;
                    case Fault.NaNWeightGradient:
                        weights.Data[1] = float.NaN;
                        break;
                }
            }

            private static void Multiply(Tensor tensor, float factor)
            {
                Span<float> data = tensor.Data;
                for (int index = 0; index < data.Length; index++)
                {
                    data[index] *= factor;
                }
            }

            private static void Add(Tensor destination, Tensor source)
            {
                Span<float> data = destination.Data;
                ReadOnlySpan<float> values = source.Data;
                for (int index = 0; index < data.Length; index++)
                {
                    data[index] += values[index];
                }
            }
        }

        /// <summary>
        /// y = s · x, with the derivative s · factor: factor 1 is right
        /// </summary>
        private sealed class Scale : ElementwiseLayer
        {
            private readonly float _scale;
            private readonly float _factor;

            public Scale(float scale, float factor)
            {
                _scale = scale;
                _factor = factor;
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                Map(inputs[0], output, x => _scale * x);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index) => _scale * _factor;
        }

        /// <summary>
        /// y = x², with the derivative 2x or the wrong one x
        /// </summary>
        private sealed class Square : ElementwiseLayer
        {
            private readonly bool _correct;

            public Square(bool correct)
            {
                _correct = correct;
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                Map(inputs[0], output, x => x * x);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index)
            {
                float x = inputs[0].Data[index];
                return _correct ? 2 * x : x;
            }
        }

        /// <summary>
        /// y = x; records which elements of the input the checker changed and G
        /// </summary>
        private sealed class Recording : ElementwiseLayer
        {
            private float[]? _original;

            public HashSet<int> Changed { get; } = new HashSet<int>();

            public float[] OutputGradient { get; private set; } = Array.Empty<float>();

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                ReadOnlySpan<float> x = inputs[0].Data;
                _original ??= x.ToArray();
                for (int index = 0; index < x.Length; index++)
                {
                    if (x[index] != _original[index])
                    {
                        Changed.Add(index);
                    }
                }

                inputs[0].CopyTo(output);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index) => 1;

            protected override void Record(Tensor outputGradient)
            {
                OutputGradient = outputGradient.ToArray();
            }
        }

        /// <summary>
        /// y = x without writing the last element; with changeInput all is written, but the backward pass changes the input
        /// </summary>
        private sealed class Lazy : ElementwiseLayer
        {
            private readonly bool _changeInput;

            public Lazy(bool changeInput)
            {
                _changeInput = changeInput;
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                int written = _changeInput ? output.ElementCount : output.ElementCount - 1;
                inputs[0].Data.Slice(0, written).CopyTo(output.Data);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index) => 1;

            public override void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                base.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, state, context);
                if (_changeInput)
                {
                    inputs[0].Data[0] += 1;
                }
            }
        }

        /// <summary>
        /// Throws on the given call of Forward
        /// </summary>
        private sealed class ThrowingLayer : ElementwiseLayer
        {
            private readonly int _throwOnForward;
            private int _calls;

            public ThrowingLayer(int throwOnForward)
            {
                _throwOnForward = throwOnForward;
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                if (++_calls == _throwOnForward)
                {
                    throw new InvalidOperationException("The layer failed.");
                }

                inputs[0].CopyTo(output);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index) => 1;
        }

        /// <summary>
        /// y = a ⊙ b: two inputs; the broken variant swaps the gradients
        /// </summary>
        private sealed class Product : ElementwiseLayer
        {
            private readonly bool _swapGradients;

            public Product(bool swapGradients)
            {
                _swapGradients = swapGradients;
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                ReadOnlySpan<float> a = inputs[0].Data;
                ReadOnlySpan<float> b = inputs[1].Data;
                Span<float> y = output.Data;
                for (int index = 0; index < y.Length; index++)
                {
                    y[index] = a[index] * b[index];
                }
            }

            public override void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                ReadOnlySpan<float> a = inputs[_swapGradients ? 0 : 1].Data;
                ReadOnlySpan<float> b = inputs[_swapGradients ? 1 : 0].Data;
                ReadOnlySpan<float> g = outputGradient.Data;
                if (inputGradients[0] is Tensor da)
                {
                    for (int index = 0; index < g.Length; index++)
                    {
                        da.Data[index] = g[index] * a[index];
                    }
                }

                if (inputGradients[1] is Tensor db)
                {
                    for (int index = 0; index < g.Length; index++)
                    {
                        db.Data[index] = g[index] * b[index];
                    }
                }
            }

        }

        /// <summary>
        /// y = w ⊙ x + w ⊙ x over the last dimension, with the same parameter w listed twice
        /// </summary>
        private sealed class TwiceShared : ElementwiseLayer
        {
            private readonly Parameter _weights = new Parameter("w", new Shape(3), Initializer.Normal(0, 1), 3, 3);

            public TwiceShared()
            {
                _weights.Initialize(new RandomGenerator(3));
            }

            public override IReadOnlyList<Parameter> Parameters => new[] { _weights, _weights };

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                ReadOnlySpan<float> x = inputs[0].Data;
                ReadOnlySpan<float> w = _weights.Value.Data;
                Span<float> y = output.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    y[index] = 2 * w[index % 3] * x[index];
                }
            }

            public override void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                ReadOnlySpan<float> x = inputs[0].Data;
                ReadOnlySpan<float> w = _weights.Value.Data;
                ReadOnlySpan<float> g = outputGradient.Data;
                if (inputGradients[0] is Tensor dx)
                {
                    for (int index = 0; index < x.Length; index++)
                    {
                        dx.Data[index] = 2 * w[index % 3] * g[index];
                    }
                }

                // Each entry adds its own term, as two uses of a shared parameter
                foreach (Tensor? dw in parameterGradients)
                {
                    if (dw != null)
                    {
                        for (int index = 0; index < x.Length; index++)
                        {
                            dw.Data[index % 3] += x[index] * g[index];
                        }
                    }
                }
            }
        }

        /// <summary>
        /// y = x ⊙ m with a random mask m of 0 and 2 from the generator of the pass, kept in the state: as dropout
        /// </summary>
        private sealed class RandomMask : ElementwiseLayer
        {
            public PassMode? LastMode { get; private set; }

            public override LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize)
            {
                return new MaskState(batchSize * inputShapes[0].ElementCount);
            }

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                LastMode = context.Mode;
                float[] mask = ((MaskState)state!).Mask;
                ReadOnlySpan<float> x = inputs[0].Data;
                Span<float> y = output.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    mask[index] = context.Random.NextFloat() < 0.5f ? 0 : 2;
                    y[index] = x[index] * mask[index];
                }
            }

            public override void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                float[] mask = ((MaskState)state!).Mask;
                ReadOnlySpan<float> g = outputGradient.Data;
                if (inputGradients[0] is Tensor dx)
                {
                    for (int index = 0; index < g.Length; index++)
                    {
                        dx.Data[index] = g[index] * mask[index];
                    }
                }
            }

            private sealed class MaskState : LayerState
            {
                public MaskState(int size)
                {
                    Mask = new float[size];
                }

                public float[] Mask { get; }
            }
        }

        /// <summary>
        /// y = s · x with a scale s in a buffer that is not trainable
        /// </summary>
        private sealed class BufferScale : ElementwiseLayer
        {
            private readonly Parameter _scale = new Parameter("scale", new Shape(1), Initializer.Constant(3), 1, 1, trainable: false);

            public BufferScale()
            {
                _scale.Initialize(new RandomGenerator(1));
            }

            public override IReadOnlyList<Parameter> Parameters => new[] { _scale };

            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                Map(inputs[0], output, x => _scale.Value[0] * x);
            }

            public override void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                Assert.That(parameterGradients, Has.Count.EqualTo(1));
                Assert.That(parameterGradients[0], Is.Null);
                base.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, state, context);
            }

            protected override float Derivative(IReadOnlyList<Tensor> inputs, int index) => _scale.Value[0];
        }

        /// <summary>
        /// A layer whose output has the shape of the first input; the backward pass multiplies G by the derivative of an element
        /// </summary>
        private abstract class ElementwiseLayer : ILayer
        {
            public virtual IReadOnlyList<Parameter> Parameters => Array.Empty<Parameter>();

            public Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];

            public virtual LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize) => null;

            public abstract void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context);

            public virtual void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context)
            {
                Record(outputGradient);
                if (inputGradients[0] is Tensor dx)
                {
                    ReadOnlySpan<float> g = outputGradient.Data;
                    for (int index = 0; index < g.Length; index++)
                    {
                        dx.Data[index] = g[index] * Derivative(inputs, index);
                    }
                }
            }

            protected static void Map(Tensor input, Tensor output, Func<float, float> function)
            {
                ReadOnlySpan<float> x = input.Data;
                Span<float> y = output.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    y[index] = function(x[index]);
                }
            }

            protected virtual float Derivative(IReadOnlyList<Tensor> inputs, int index) => throw new NotSupportedException();

            protected virtual void Record(Tensor outputGradient)
            {
            }
        }

        /// <summary>
        /// L = ½·Σ (p − t)², the gradient p − t, with a deliberate error
        /// </summary>
        public sealed class BrokenLoss : ILoss
        {
            private readonly Fault _fault;
            private int _valueCalls;

            public BrokenLoss(Fault fault)
            {
                _fault = fault;
            }

            public enum Fault
            {
                None,
                HalfGradient,
                WrongSign,
                WrongElement,
                GradientNotWritten,
                GradientAccumulated,
                OtherValue,
                SlightlyOtherValue,
                RoundedValue,
                ChangesPredicted,
                ChangesExpected,
                InfiniteValue,
                NaNValue,
                ThrowsInCheck,
            }

            public double Value(Tensor predicted, Tensor expected)
            {
                _valueCalls++;
                if (_fault == Fault.ThrowsInCheck && _valueCalls == 3)
                {
                    throw new InvalidOperationException("The loss fails.");
                }

                if (_fault == Fault.ChangesExpected)
                {
                    expected.Data[0] += 1;
                }

                if (_fault == Fault.InfiniteValue)
                {
                    return double.PositiveInfinity;
                }

                if (_fault == Fault.NaNValue)
                {
                    return double.NaN;
                }

                double sum = 0;
                for (int index = 0; index < predicted.ElementCount; index++)
                {
                    double difference = (double)predicted.Data[index] - expected.Data[index];
                    sum += 0.5 * difference * difference;
                }

                return sum;
            }

            public double Gradient(Tensor predicted, Tensor expected, Tensor gradient)
            {
                int count = predicted.ElementCount;
                for (int index = 0; index < count; index++)
                {
                    int source = _fault == Fault.WrongElement ? (index + 1) % count : index;
                    float difference = predicted.Data[source] - expected.Data[source];
                    switch (_fault)
                    {
                        case Fault.HalfGradient:
                            gradient.Data[index] = difference / 2;
                            break;
                        case Fault.WrongSign:
                            gradient.Data[index] = -difference;
                            break;
                        case Fault.GradientNotWritten when index == 1:
                            break;
                        case Fault.GradientAccumulated:
                            gradient.Data[index] += difference;
                            break;
                        default:
                            gradient.Data[index] = difference;
                            break;
                    }
                }

                if (_fault == Fault.ChangesPredicted)
                {
                    predicted.Data[0] += 1;
                }

                double value = Value(predicted, expected);
                switch (_fault)
                {
                    case Fault.OtherValue:
                        return 2 * value;
                    case Fault.SlightlyOtherValue:
                        // 10⁻⁶: below the tolerance of the gradients, but not the rounding of a sum in double
                        return value * (1 + 1e-6);
                    case Fault.RoundedValue:
                        // Another order of the sums in double
                        return value * (1 + 1e-12);
                    default:
                        return value;
                }
            }
        }
    }
}
