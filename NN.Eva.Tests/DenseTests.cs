using System;
using NN.Eva.Layers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class DenseTests
    {
        // units = 2, inputs = 3; the expected values below are computed by hand
        private static readonly float[] WeightValues = { 1, 2, 3, -1, 0, 2 };
        private static readonly float[] BiasValues = { 0.5f, -1 };
        private static readonly float[] Rows = { 1, 0, -1, 2, 1, 0.5f, 0, 0, 0, -1, 1, 1 };
        private static readonly float[] RowOutputs = { -1.5f, -4, 6, -2, 0.5f, -1, 4.5f, 2 };

        [Test]
        public void Constructor_Defaults()
        {
            var dense = new Dense(4);

            Assert.That(dense.Units, Is.EqualTo(4));
            Assert.That(dense.Inputs, Is.Zero);
            Assert.That(dense.WeightInitializer, Is.SameAs(Initializer.XavierUniform()));
            Assert.That(dense.BiasInitializer, Is.SameAs(Initializer.Zeros));
            Assert.That(dense.Parameters, Is.Empty);
            Assert.That(dense.ToString(), Is.EqualTo("Dense(4)"));
        }

        [TestCase(0)]
        [TestCase(-1)]
        public void Constructor_UnitsNotPositive_Throws(int units)
        {
            Assert.That(() => new Dense(units), Throws.TypeOf<ArgumentOutOfRangeException>()
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("units"));
        }

        [Test]
        public void NotBuilt_Throws()
        {
            var dense = new Dense(2);
            var input = new Tensor(new Shape(1, 3));
            var output = new Tensor(new Shape(1, 2));

            Assert.That(() => dense.Weights, Throws.InvalidOperationException);
            Assert.That(() => dense.Bias, Throws.InvalidOperationException);
            Assert.That(() => dense.Initialize(new RandomGenerator(1)), Throws.InvalidOperationException);
            Assert.That(() => dense.CreateState(new[] { new Shape(3) }, 1), Throws.InvalidOperationException);
            Assert.That(() => dense.Forward(new[] { input }, output, null), Throws.InvalidOperationException);
        }

        [Test]
        public void Build_CreatesParameters_ReturnsOutputShape()
        {
            var dense = new Dense(2);

            Shape output = dense.Build(new[] { new Shape(5, 3) });

            Assert.That(output, Is.EqualTo(new Shape(5, 2)));
            Assert.That(dense.Inputs, Is.EqualTo(3));
            Assert.That(dense.Parameters, Is.EqualTo(new[] { dense.Weights, dense.Bias }));
            Assert.That(dense.Weights.ToString(), Is.EqualTo("weights [2, 3]"));
            Assert.That(dense.Bias.ToString(), Is.EqualTo("bias [2]"));
        }

        [Test]
        public void Build_Again_SameLastDimension_KeepsParameters()
        {
            var dense = new Dense(2);
            dense.Build(new[] { new Shape(3) });
            Parameter weights = dense.Weights;

            Shape output = dense.Build(new[] { new Shape(4, 3) });

            Assert.That(output, Is.EqualTo(new Shape(4, 2)));
            Assert.That(dense.Weights, Is.SameAs(weights));
        }

        [Test]
        public void Build_Again_OtherLastDimension_ThrowsWithShapes()
        {
            var dense = new Dense(2);
            dense.Build(new[] { new Shape(3) });

            Assert.That(() => dense.Build(new[] { new Shape(4) }), Throws.ArgumentException
                .With.Message.Contains("Dense(2)").And.Message.Contains("3").And.Message.Contains("[4]")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
        }

        [Test]
        public void Build_WrongArguments_Throws()
        {
            var dense = new Dense(2);

            Assert.That(() => dense.Build(null!), Throws.ArgumentNullException);
            Assert.That(() => dense.Build(new Shape[] { null! }), Throws.ArgumentNullException);
            Assert.That(() => dense.Build(Array.Empty<Shape>()), Throws.ArgumentException);
            Assert.That(() => dense.Build(new[] { new Shape(3), new Shape(3) }), Throws.ArgumentException
                .With.Message.Contains("inputs").And.Message.Contains("2"));
            Assert.That(dense.Parameters, Is.Empty);
        }

        [Test]
        public void Forward_Rank2_EqualsHandComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            output.Fill(99);   // overwritten

            dense.Forward(new[] { input }, output, null);

            Assert.That(output.ToArray(), Is.EqualTo(new[] { -1.5f, -4, 6, -2 }));
        }

        [Test]
        public void Forward_Rank3_EqualsHandComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 2, 3), Rows);
            var output = new Tensor(new Shape(2, 2, 2));

            dense.Forward(new[] { input }, output, null);

            Assert.That(output[0, 0, 0], Is.EqualTo(-1.5f));
            Assert.That(output[0, 1, 0], Is.EqualTo(6));
            Assert.That(output[1, 0, 1], Is.EqualTo(-1));
            Assert.That(output[1, 1, 0], Is.EqualTo(4.5f));
            Assert.That(output.ToArray(), Is.EqualTo(RowOutputs));
        }

        [Test]
        public void Forward_Rank1_OneRow()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(3), Rows.AsSpan(9, 3));
            var output = new Tensor(new Shape(2));

            dense.Forward(new[] { input }, output, null);

            Assert.That(output.ToArray(), Is.EqualTo(new[] { 4.5f, 2 }));
        }

        [Test]
        public void Forward_SmallerBatchThanState_UsesViews()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(4, 3), Rows);
            var output = new Tensor(new Shape(4, 2));
            output.Fill(99);
            LayerState? state = dense.CreateState(new[] { new Shape(3) }, 4);

            dense.Forward(new[] { input.Slice(1, 2) }, output.Slice(1, 2), state);

            Assert.That(output.ToArray(), Is.EqualTo(new[] { 99, 99, 6, -2, 0.5f, -1, 99, 99 }));
        }

        [Test]
        public void Forward_WrongShapes_ThrowsWithShapes()
        {
            Dense dense = CreateDense();
            Tensor[] inputs = { new Tensor(new Shape(2, 3)) };

            Assert.That(() => dense.Forward(new[] { new Tensor(new Shape(2, 4)) }, new Tensor(new Shape(2, 2)), null),
                Throws.ArgumentException.With.Message.Contains("[2, 4]").And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(2, 3)), null),
                Throws.ArgumentException.With.Message.Contains("[2, 2]").And.Message.Contains("[2, 3]")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(3, 2)), null), Throws.ArgumentException);
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(2, 1, 2)), null), Throws.ArgumentException);
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(4)), null), Throws.ArgumentException);
            Assert.That(() => dense.Forward(new[] { inputs[0], inputs[0] }, new Tensor(new Shape(2, 2)), null), Throws.ArgumentException);
            Assert.That(() => dense.Forward(null!, new Tensor(new Shape(2, 2)), null), Throws.ArgumentNullException);
            Assert.That(() => dense.Forward(new Tensor[] { null! }, new Tensor(new Shape(2, 2)), null), Throws.ArgumentNullException);
            Assert.That(() => dense.Forward(inputs, null!, null), Throws.ArgumentNullException);
        }

        [Test]
        public void Backward_EqualsHandComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            var outputGradient = new Tensor(new Shape(2, 2), new[] { 1, -1, 0.5f, 2 });
            var inputGradient = new Tensor(new Shape(2, 3));
            inputGradient.Fill(99);   // overwritten
            dense.Forward(new[] { input }, output, null);

            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.EqualTo(new[] { 2, 0.5f, -0.75f, 3, 2, 2 }));
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 1.5f, 1 }));
            Assert.That(inputGradient.ToArray(), Is.EqualTo(new[] { 2, 2, 1, -1.5f, 1, 5.5f }));
            Assert.That(output.ToArray(), Is.EqualTo(new[] { -1.5f, -4, 6, -2 }));
            Assert.That(input.ToArray(), Is.EqualTo(Rows.AsSpan(0, 6).ToArray()));
        }

        [Test]
        public void Backward_Twice_AccumulatesParameters_OverwritesInput()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            var outputGradient = new Tensor(new Shape(2, 2), new[] { 1, -1, 0.5f, 2 });
            var inputGradient = new Tensor(new Shape(2, 3));
            dense.Forward(new[] { input }, output, null);

            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null);
            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.EqualTo(new[] { 4, 1, -1.5f, 6, 4, 4 }));
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 3, 2 }));
            Assert.That(inputGradient.ToArray(), Is.EqualTo(new[] { 2, 2, 1, -1.5f, 1, 5.5f }));
        }

        [Test]
        public void Backward_NullGradients_NotComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            var outputGradient = new Tensor(new Shape(2, 2), new[] { 1, -1, 0.5f, 2 });
            var inputGradient = new Tensor(new Shape(2, 3));
            dense.Forward(new[] { input }, output, null);

            // A frozen weight: the pass gives no buffer for it; the gradient by the input is still computed
            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, new[] { null, dense.Bias.Gradient }, null);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 1.5f, 1 }));
            Assert.That(inputGradient.ToArray(), Is.EqualTo(new[] { 2, 2, 1, -1.5f, 1, 5.5f }));

            // No gradient by the input: only the parameters
            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, new[] { dense.Weights.Gradient, null }, null);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.EqualTo(new[] { 2, 0.5f, -0.75f, 3, 2, 2 }));
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 1.5f, 1 }));
        }

        [Test]
        public void Backward_OwnBuffers_ParameterGradientsUntouched()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            var outputGradient = new Tensor(new Shape(2, 2), new[] { 1, -1, 0.5f, 2 });
            var weights = new Tensor(new Shape(2, 3));
            var bias = new Tensor(new Shape(2));
            dense.Forward(new[] { input }, output, null);

            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, new[] { weights, bias }, null);

            Assert.That(weights.ToArray(), Is.EqualTo(new[] { 2, 0.5f, -0.75f, 3, 2, 2 }));
            Assert.That(bias.ToArray(), Is.EqualTo(new[] { 1.5f, 1 }));
            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.All.Zero);
        }

        [Test]
        public void Backward_Rank3_EqualsRank2OverRows()
        {
            float[] gradient = { 1, -1, 0.5f, 2, -2, 3, 0.25f, 1 };
            Dense flat = CreateDense();
            Dense deep = CreateDense();
            var flatInputGradient = new Tensor(new Shape(4, 3));
            var deepInputGradient = new Tensor(new Shape(2, 2, 3));

            BackwardOnce(flat, new Shape(4, 3), new Shape(4, 2), gradient, flatInputGradient);
            BackwardOnce(deep, new Shape(2, 2, 3), new Shape(2, 2, 2), gradient, deepInputGradient);

            Assert.That(deep.Weights.Gradient.ToArray(), Is.EqualTo(flat.Weights.Gradient.ToArray()));
            Assert.That(deep.Bias.Gradient.ToArray(), Is.EqualTo(flat.Bias.Gradient.ToArray()));
            Assert.That(deepInputGradient.ToArray(), Is.EqualTo(flatInputGradient.ToArray()));
            Assert.That(flat.Bias.Gradient.ToArray(), Is.EqualTo(new[] { -0.25f, 5 }));
        }

        [Test]
        public void Backward_WrongArguments_Throws()
        {
            Dense dense = CreateDense();
            Tensor[] inputs = { new Tensor(new Shape(2, 3)) };
            var output = new Tensor(new Shape(2, 2));
            var gradient = new Tensor(new Shape(2, 2));
            Tensor?[] inputGradients = { new Tensor(new Shape(2, 3)) };
            Tensor?[] parameterGradients = Gradients(dense);

            Assert.That(() => dense.Backward(inputs, output, new Tensor(new Shape(2, 3)), inputGradients, parameterGradients, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("outputGradient"));
            Assert.That(() => dense.Backward(inputs, output, gradient, new Tensor?[] { new Tensor(new Shape(3, 2)) }, parameterGradients, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, new Tensor?[] { null, null }, parameterGradients, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, new[] { dense.Bias.Gradient, null }, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, new[] { dense.Weights.Gradient }, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => dense.Backward(inputs, new Tensor(new Shape(3, 2)), gradient, inputGradients, parameterGradients, null),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Backward(null!, output, gradient, inputGradients, parameterGradients, null), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, null!, gradient, inputGradients, parameterGradients, null), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, null!, inputGradients, parameterGradients, null), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, gradient, null!, parameterGradients, null), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, null!, null), Throws.ArgumentNullException);

            // Nothing was written before a check failed
            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.All.Zero);
        }

        [Test]
        public void Initialize_XavierUniformWeights_ZeroBiases()
        {
            var dense = new Dense(4);
            dense.Build(new[] { new Shape(6) });
            dense.Bias.Value.Fill(7);
            var random = new RandomGenerator(42);
            var expected = new Tensor(new Shape(4, 6));
            var expectedRandom = new RandomGenerator(42);
            Initializer.XavierUniform().Initialize(expected, 6, 4, expectedRandom);

            dense.Initialize(random);

            Assert.That(dense.Weights.Value.ToArray(), Is.EqualTo(expected.ToArray()));
            Assert.That(dense.Bias.Value.ToArray(), Is.All.Zero);
            // The biases took no random numbers
            Assert.That(random.NextUInt64(), Is.EqualTo(expectedRandom.NextUInt64()));
        }

        [Test]
        public void Initialize_OwnInitializers_FanInAndFanOut()
        {
            var weights = new RecordingInitializer();
            var bias = new RecordingInitializer();
            var dense = new Dense(4, weights, bias);
            dense.Build(new[] { new Shape(2, 6) });

            dense.Initialize(new RandomGenerator(1));

            Assert.That(weights.Calls, Is.EqualTo(new[] { "[4, 6] 6 4" }));
            Assert.That(bias.Calls, Is.EqualTo(new[] { "[4] 6 4" }));
            Assert.That(() => dense.Initialize(null!), Throws.ArgumentNullException);
        }

        [Test]
        public void CreateState_Null_ChecksArguments()
        {
            Dense dense = CreateDense();

            Assert.That(dense.CreateState(new[] { new Shape(3) }, 8), Is.Null);
            Assert.That(() => dense.CreateState(new[] { new Shape(3) }, 0), Throws.TypeOf<ArgumentOutOfRangeException>());
            Assert.That(() => dense.CreateState(null!, 8), Throws.ArgumentNullException);
        }

#if NET
        [Test]
        public void ForwardAndBackward_AllocateNothing()
        {
            var dense = new Dense(16);
            dense.Build(new[] { new Shape(32) });
            dense.Initialize(new RandomGenerator(5));
            Tensor[] inputs = { new Tensor(new Shape(8, 32)) };
            var output = new Tensor(new Shape(8, 16));
            var outputGradient = new Tensor(new Shape(8, 16));
            Tensor?[] inputGradients = { new Tensor(new Shape(8, 32)) };
            Tensor?[] parameterGradients = Gradients(dense);
            dense.Forward(inputs, output, null);   // the methods are compiled before the measurement
            dense.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, null);

            long before = GC.GetAllocatedBytesForCurrentThread();
            dense.Forward(inputs, output, null);
            dense.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, null);

            Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.Zero);
        }
#endif

        private static Dense CreateDense()
        {
            var dense = new Dense(2);
            dense.Build(new[] { new Shape(3) });
            new Tensor(new Shape(2, 3), WeightValues).CopyTo(dense.Weights.Value);
            new Tensor(new Shape(2), BiasValues).CopyTo(dense.Bias.Value);
            return dense;
        }

        private static Tensor?[] Gradients(Dense dense)
        {
            return new Tensor?[] { dense.Weights.Gradient, dense.Bias.Gradient };
        }

        private static void BackwardOnce(Dense dense, Shape inputShape, Shape outputShape, float[] gradient, Tensor inputGradient)
        {
            var input = new Tensor(inputShape, Rows);
            var output = new Tensor(outputShape);
            dense.Forward(new[] { input }, output, null);
            dense.Backward(new[] { input }, output, new Tensor(outputShape, gradient), new Tensor?[] { inputGradient }, Gradients(dense), null);
        }

        private sealed class RecordingInitializer : Initializer
        {
            public System.Collections.Generic.List<string> Calls { get; } = new System.Collections.Generic.List<string>();

            protected override void Fill(Tensor value, int fanIn, int fanOut, RandomGenerator random)
            {
                Calls.Add($"{value.Shape} {fanIn} {fanOut}");
            }
        }
    }
}
