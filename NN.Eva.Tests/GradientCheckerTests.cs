using System;
using System.Collections.Generic;
using NN.Eva.Layers;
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
            Assert.That(result.WorstError, Is.LessThan(1e-3), result.ToString());
            Assert.That(result.ToString(), Does.StartWith("Passed: the relative error "));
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
        public void Dense_Large_SampledElements()
        {
            Dense dense = CreateDense(64, 48);
            Tensor input = Normal(new Shape(8, 48), 3);
            var checker = new GradientChecker { MaxElementsPerTensor = 10 };

            GradientCheckResult result = checker.CheckLayer(dense, new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(30));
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
            Assert.That(other.WorstAnalytic, Is.Not.EqualTo(first.WorstAnalytic));
        }

        [TestCase(BrokenDense.Fault.ScaledInputGradient, "input 0")]
        [TestCase(BrokenDense.Fault.ScaledWeightGradient, "weights")]
        [TestCase(BrokenDense.Fault.NoBiasGradient, "bias")]
        [TestCase(BrokenDense.Fault.AccumulatedInputGradient, "input 0")]
        [TestCase(BrokenDense.Fault.OverwrittenParameterGradients, "weights")]
        public void BrokenLayer_Fails_NamesTensor(BrokenDense.Fault fault, string tensor)
        {
            var layer = new BrokenDense(CreateDense(3, 5), fault);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Passed, Is.False, result.ToString());
            Assert.That(result.WorstTensor, Is.EqualTo(tensor), result.ToString());
            Assert.That(result.ToString(), Does.StartWith("Failed: the relative error ").And.Contain(" > 0.01 at " + tensor + " ["));
        }

        [Test]
        public void BrokenLayer_ReportsWorstElement()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.ScaledInputGradient);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.WorstIndex, Has.Count.EqualTo(2));
            Assert.That(result.WorstIndex[0], Is.InRange(0, 3));
            Assert.That(result.WorstIndex[1], Is.InRange(0, 4));
            Assert.That(result.WorstAnalytic, Is.EqualTo(1.5 * result.WorstNumeric).Within(0.1).Percent);
            Assert.That(result.WorstError, Is.EqualTo(1.0 / 3).Within(1e-3));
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
            Assert.That(result.WorstError, Is.EqualTo(0.5).Within(1e-2), result.ToString());
        }

        [Test]
        public void TwoInputs_BothChecked()
        {
            var layer = new Product(swapGradients: false);
            Tensor[] inputs = { Normal(new Shape(2, 3), 5), Normal(new Shape(2, 3), 6) };

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, inputs);

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.CheckedCount, Is.EqualTo(12));

            GradientCheckResult broken = new GradientChecker().CheckLayer(new Product(swapGradients: true), inputs);
            Assert.That(broken.Passed, Is.False);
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
        public void LargeInputs_DividesByRealStep()
        {
            // Near 30000 the spacing of float is 2⁻⁹: x ± 0.01 rounds to a step of 0.01953125, not 0.02.
            // Divided by 0.02 the numeric gradient would be 2.3% smaller
            var input = new Tensor(new Shape(2, 3));
            input.Fill(30000);

            GradientCheckResult result = new GradientChecker().CheckLayer(new Identity(), new[] { input });

            Assert.That(result.Passed, result.ToString());
            Assert.That(result.WorstError, Is.LessThan(1e-6), result.ToString());
        }

        [Test]
        public void NotFiniteGradient_InfiniteError()
        {
            var layer = new BrokenDense(CreateDense(3, 5), BrokenDense.Fault.NaNWeightGradient);

            GradientCheckResult result = new GradientChecker().CheckLayer(layer, new[] { Normal(new Shape(4, 5), 1) });

            Assert.That(result.Passed, Is.False);
            Assert.That(result.WorstError, Is.EqualTo(double.PositiveInfinity));
            Assert.That(result.WorstTensor, Is.EqualTo("weights"));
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
            Assert.That(() => checker.CheckLayer(dense, new[] { new Tensor(new Shape(5)) }), Throws.ArgumentException
                .With.Message.StartsWith("Input 0 [5] must have the batch as the first dimension and at least one more."));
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
            Assert.That(checker.MinimumMagnitude, Is.EqualTo(1e-2));
            Assert.That(checker.MaxElementsPerTensor, Is.EqualTo(100));
            Assert.That(checker.Mode, Is.EqualTo(PassMode.Training));
            Assert.That(checker.Seed, Is.Zero);

            Assert.That(() => checker.Step = 0, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Step = float.NaN, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Step = float.PositiveInfinity, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Tolerance = -1, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.Tolerance = double.NaN, Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => checker.MinimumMagnitude = 0, Throws.TypeOf<ArgumentOutOfRangeException>());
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
                Tensor inputGradient = inputGradients[0]!;
                Tensor weights = parameterGradients[0]!;
                Tensor bias = parameterGradients[1]!;
                switch (_fault)
                {
                    case Fault.NoBiasGradient:
                        _dense.Backward(inputs, output, outputGradient, inputGradients, new[] { weights, null }, state, context);
                        return;
                    case Fault.AccumulatedInputGradient:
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
                    case Fault.ScaledInputGradient:
                        Scale(inputGradient, 1.5f);
                        break;
                    case Fault.SlightlyScaledInputGradient:
                        Scale(inputGradient, 1.005f);
                        break;
                    case Fault.ScaledWeightGradient:
                        Scale(weights, 1.5f);   // the buffer starts as 1: scaled is the sum, so the error shows too
                        break;
                    case Fault.NaNWeightGradient:
                        weights.Data[1] = float.NaN;
                        break;
                }
            }

            private static void Scale(Tensor tensor, float factor)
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
        /// y = x
        /// </summary>
        private sealed class Identity : ElementwiseLayer
        {
            public override void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
            {
                inputs[0].CopyTo(output);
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
                outputGradient.CopyTo(inputGradients[0]!);
            }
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
                ReadOnlySpan<float> x = inputs[0].Data;
                Span<float> y = output.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    y[index] = x[index] * x[index];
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
                ReadOnlySpan<float> g = outputGradient.Data;
                Span<float> dx = inputGradients[0]!.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    dx[index] = g[index] * (_correct ? 2 * x[index] : x[index]);
                }
            }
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

            public override Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];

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
                Span<float> da = inputGradients[0]!.Data;
                Span<float> db = inputGradients[1]!.Data;
                for (int index = 0; index < g.Length; index++)
                {
                    da[index] = g[index] * a[index];
                    db[index] = g[index] * b[index];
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
                Span<float> dx = inputGradients[0]!.Data;
                for (int index = 0; index < g.Length; index++)
                {
                    dx[index] = g[index] * mask[index];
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
                ReadOnlySpan<float> x = inputs[0].Data;
                Span<float> y = output.Data;
                for (int index = 0; index < x.Length; index++)
                {
                    y[index] = _scale.Value[0] * x[index];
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
                Assert.That(parameterGradients, Has.Count.EqualTo(1));
                Assert.That(parameterGradients[0], Is.Null);
                ReadOnlySpan<float> g = outputGradient.Data;
                Span<float> dx = inputGradients[0]!.Data;
                for (int index = 0; index < g.Length; index++)
                {
                    dx[index] = _scale.Value[0] * g[index];
                }
            }
        }

        /// <summary>
        /// A layer without parameters whose output has the shape of the first input
        /// </summary>
        private abstract class ElementwiseLayer : ILayer
        {
            public virtual IReadOnlyList<Parameter> Parameters => Array.Empty<Parameter>();

            public virtual Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];

            public virtual LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize) => null;

            public abstract void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context);

            public abstract void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context);
        }
    }
}
