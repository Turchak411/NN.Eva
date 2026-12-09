using System;
using NN.Eva.Layers;
using NN.Eva.Losses;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// Examples that are numbers: the shape of one example <see cref="Shape.Scalar"/>, a batch <c>[batch]</c>
    /// (docs/GENERATIVE_PLAN.md, 2.1)
    /// </summary>
    public class ScalarExampleTests
    {
        private static readonly PassContext Context = new PassContext(PassMode.Training, new RandomGenerator(1));

        [Test]
        public void ElementwiseActivation_TakesScalarExamples()
        {
            Assert.That(Activation.Tanh.Build(new[] { Shape.Scalar }), Is.EqualTo(Shape.Scalar));
            Assert.That(Activation.Tanh.CreateState(new[] { Shape.Scalar }, 4), Is.Null);

            var input = new Tensor(new Shape(4), new[] { -1f, 0, 0.5f, 2 });
            var output = new Tensor(new Shape(4));
            Activation.Tanh.Forward(new[] { input }, output, null, Context);
            Assert.That(output.ToArray(), Is.EqualTo(new[] { Math.Tanh(-1), 0, Math.Tanh(0.5), Math.Tanh(2) }).Within(1e-6));

            GradientCheckResult result = new GradientChecker().CheckLayer(Activation.Silu, new[] { input });
            Assert.That(result.Passed, Is.True, result.ToString());
        }

        [Test]
        public void ScalarTensor_NoBatch_Rejected()
        {
            Assert.That(
                () => Activation.Tanh.Forward(new[] { new Tensor(Shape.Scalar) }, new Tensor(Shape.Scalar), null, Context),
                Throws.ArgumentException.With.Message.StartsWith("Tanh expects the input [batch, ...]: the batch first; the input is [].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
        }

        [Test]
        public void Softmax_NeedsADimension()
        {
            Assert.That(
                () => Activation.Softmax().Build(new[] { Shape.Scalar }),
                Throws.ArgumentException.With.Message.StartsWith("Softmax works over the last dimension of an example; the example is a number [].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
            Assert.That(() => Activation.Softmax().CreateState(new[] { Shape.Scalar }, 2), Throws.ArgumentException);
            Assert.That(
                () => Activation.Softmax().Forward(new[] { new Tensor(new Shape(3)) }, new Tensor(new Shape(3)), null, Context),
                Throws.ArgumentException.With.Message.StartsWith("Softmax expects the input [batch, ...]: the batch first and the rank at least 2; the input is [3]."));
        }

        [Test]
        public void Dense_NeedsADimension()
        {
            var dense = new Dense(3);
            Assert.That(
                () => dense.Build(new[] { Shape.Scalar }),
                Throws.ArgumentException.With.Message.StartsWith("Dense(3) expects an example with the inputs as the last dimension; the example is a number [].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
            Assert.That(dense.Parameters, Is.Empty, "the failed Build changes nothing");

            dense.Build(new[] { new Shape(2) });
            Assert.That(() => dense.Build(new[] { Shape.Scalar }), Throws.ArgumentException.With.Message.StartsWith("Dense(3) expects an example"));
            Assert.That(() => dense.CreateState(new[] { Shape.Scalar }, 2), Throws.ArgumentException.With.Message.StartsWith("Dense(3) expects an example"));
        }

        [Test]
        public void Loss_ScalarExamples_BatchOfValues()
        {
            // The examples are numbers: the predicted and the expected values are [batch]
            var predicted = new Tensor(new Shape(3), new[] { 1f, 2, 3 });
            var expected = new Tensor(new Shape(3), new[] { 0f, 2, 5 });
            Assert.That(Loss.MeanSquaredError(LossReduction.SumPerExample).Value(predicted, expected), Is.EqualTo(5.0 / 3));
        }

        [Test]
        public void Loss_NoBatch_Rejected()
        {
            var scalar = new Tensor(Shape.Scalar);
            Assert.That(
                () => Loss.MeanSquaredError(LossReduction.SumPerExample).Value(scalar, scalar),
                Throws.ArgumentException.With.Message.StartsWith("MeanSquaredError(SumPerExample) expects the predicted values [batch, ...] with the batch first; they are [].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("predicted"));
            Assert.That(
                () => Loss.CrossEntropy().Gradient(new Tensor(new Shape(3)), scalar, new Tensor(new Shape(3))),
                Throws.ArgumentException.With.Message.StartsWith("CrossEntropy expects the logits [batch, ..., classes]")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("expected"));
        }
    }
}
