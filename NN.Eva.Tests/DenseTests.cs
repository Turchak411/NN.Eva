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
        private static readonly PassContext Context = new PassContext(PassMode.Training, new RandomGenerator(1));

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
            Tensor[] inputs = { new Tensor(new Shape(1, 3)) };
            var output = new Tensor(new Shape(1, 2));

            Assert.That(() => dense.Weights, Throws.InvalidOperationException);
            Assert.That(() => dense.Bias, Throws.InvalidOperationException);
            Assert.That(() => dense.CreateState(new[] { new Shape(3) }, 1), Throws.InvalidOperationException);
            Assert.That(() => dense.Forward(inputs, output, null, Context), Throws.InvalidOperationException);
            Assert.That(() => dense.Backward(inputs, output, output, new Tensor?[] { null }, new Tensor?[] { null, null }, null, Context),
                Throws.InvalidOperationException);
        }

        [Test]
        public void Build_CreatesParameters_ReturnsOutputShape()
        {
            var dense = new Dense(2);

            Shape output = dense.Build(new[] { new Shape(5, 3) });

            Assert.That(output, Is.EqualTo(new Shape(5, 2)));
            Assert.That(dense.Inputs, Is.EqualTo(3));
            Assert.That(dense.Parameters, Is.EqualTo(new[] { dense.Weights, dense.Bias }));
            Assert.That(dense.Parameters, Is.Not.InstanceOf<Parameter[]>());
            Assert.That(dense.Weights.ToString(), Is.EqualTo("weights [2, 3]"));
            Assert.That(dense.Bias.ToString(), Is.EqualTo("bias [2]"));
            Assert.That(dense.Weights.Initializer, Is.SameAs(dense.WeightInitializer));
            Assert.That(dense.Bias.Initializer, Is.SameAs(dense.BiasInitializer));
            foreach (Parameter parameter in dense.Parameters)
            {
                Assert.That(parameter.FanIn, Is.EqualTo(3));
                Assert.That(parameter.FanOut, Is.EqualTo(2));
                Assert.That(parameter.Trainable, Is.True);
            }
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
                .With.Message.StartsWith("Dense(2) was built for 3 inputs, so the last dimension of the input must be 3; the input is [4].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
        }

        [Test]
        public void Build_WrongArguments_Throws()
        {
            var dense = new Dense(2);

            Assert.That(() => dense.Build(null!), Throws.ArgumentNullException);
            Assert.That(() => dense.Build(new Shape[] { null! }), Throws.ArgumentNullException);
            Assert.That(() => dense.Build(Array.Empty<Shape>()), Throws.ArgumentException
                .With.Message.StartsWith("The number of inputs of Dense(2) must be 1; it is 0."));
            Assert.That(() => dense.Build(new[] { new Shape(3), new Shape(3) }), Throws.ArgumentException
                .With.Message.StartsWith("The number of inputs of Dense(2) must be 1; it is 2.")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
            Assert.That(dense.Parameters, Is.Empty);
        }

        [Test]
        public void Build_OutputTooLarge_ChangesNothing()
        {
            var dense = new Dense(100000);

            Assert.That(() => dense.Build(new[] { new Shape(30000, 10) }), Throws.ArgumentException
                .With.Message.StartsWith("Dense(100000) cannot take the input [30000, 10]:")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));

            Assert.That(dense.Parameters, Is.Empty);
            Assert.That(dense.Inputs, Is.Zero);
            Assert.That(dense.Build(new[] { new Shape(5) }), Is.EqualTo(new Shape(100000)));
        }

        [Test]
        public void Build_WeightsTooLarge_ChangesNothing()
        {
            var dense = new Dense(1 << 20);

            Assert.That(() => dense.Build(new[] { new Shape(1 << 12) }), Throws.ArgumentException
                .With.Message.StartsWith("Dense(1048576) cannot take the input [4096]:")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));

            Assert.That(dense.Parameters, Is.Empty);
            Assert.That(dense.Inputs, Is.Zero);
        }

        [Test]
        public void Forward_Rank2_EqualsHandComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            output.Fill(99);   // overwritten

            dense.Forward(new[] { input }, output, null, Context);

            Assert.That(output.ToArray(), Is.EqualTo(new[] { -1.5f, -4, 6, -2 }));
        }

        [Test]
        public void Forward_Rank3_EqualsHandComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 2, 3), Rows);
            var output = new Tensor(new Shape(2, 2, 2));

            dense.Forward(new[] { input }, output, null, Context);

            Assert.That(output[0, 0, 0], Is.EqualTo(-1.5f));
            Assert.That(output[0, 1, 0], Is.EqualTo(6));
            Assert.That(output[1, 0, 1], Is.EqualTo(-1));
            Assert.That(output[1, 1, 0], Is.EqualTo(4.5f));
            Assert.That(output.ToArray(), Is.EqualTo(RowOutputs));
        }

        [Test]
        public void Forward_InferenceMode_Same()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(4, 3), Rows);
            var output = new Tensor(new Shape(4, 2));

            dense.Forward(new[] { input }, output, null, new PassContext(PassMode.Inference, new RandomGenerator(2)));

            Assert.That(output.ToArray(), Is.EqualTo(RowOutputs));
        }

        [Test]
        public void Forward_Rank1_ThrowsNoBatch()
        {
            Dense dense = CreateDense();

            Assert.That(() => dense.Forward(new[] { new Tensor(new Shape(3)) }, new Tensor(new Shape(2)), null, Context), Throws.ArgumentException
                .With.Message.StartsWith("Dense(2) expects the input [batch, ..., 3]: the batch first and 3 last; the input is [3].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
        }

        [Test]
        public void Forward_SmallerBatchThanState_UsesViews()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(4, 3), Rows);
            var output = new Tensor(new Shape(4, 2));
            output.Fill(99);
            LayerState? state = dense.CreateState(new[] { new Shape(3) }, 4);

            dense.Forward(new[] { input.Slice(1, 2) }, output.Slice(1, 2), state, Context);

            Assert.That(output.ToArray(), Is.EqualTo(new[] { 99, 99, 6, -2, 0.5f, -1, 99, 99 }));
        }

        [Test]
        public void Forward_WrongShapes_ThrowsWithShapes()
        {
            Dense dense = CreateDense();
            Tensor[] inputs = { new Tensor(new Shape(2, 3)) };

            Assert.That(() => dense.Forward(new[] { new Tensor(new Shape(2, 4)) }, new Tensor(new Shape(2, 2)), null, Context),
                Throws.ArgumentException.With.Message.Contains("[2, 4]").And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputs"));
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(2, 3)), null, Context), Throws.ArgumentException
                .With.Message.StartsWith("For the input [2, 3] the output of Dense(2) must be [2, 2]; it is [2, 3].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(3, 2)), null, Context), Throws.ArgumentException);
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(2, 1, 2)), null, Context), Throws.ArgumentException);
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(4)), null, Context), Throws.ArgumentException);
            Assert.That(() => dense.Forward(new[] { new Tensor(new Shape(2, 2, 3)) }, new Tensor(new Shape(2, 3, 2)), null, Context),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Forward(new[] { inputs[0], inputs[0] }, new Tensor(new Shape(2, 2)), null, Context), Throws.ArgumentException
                .With.Message.StartsWith("The number of inputs of Dense(2) must be 1; it is 2."));
            Assert.That(() => dense.Forward(null!, new Tensor(new Shape(2, 2)), null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Forward(new Tensor[] { null! }, new Tensor(new Shape(2, 2)), null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Forward(inputs, null!, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Forward(inputs, new Tensor(new Shape(2, 2)), null, null!), Throws.ArgumentNullException
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("context"));
        }

        [Test]
        public void Forward_OutputOverlaps_Throws()
        {
            Dense dense = CreateDense();
            var buffer = new Tensor(new Shape(4, 3));
            Tensor input = buffer.Slice(0, 2);                  // elements 0-5
            Tensor output = buffer.Reshape(6, 2).Slice(2, 2);   // elements 4-7

            Assert.That(() => dense.Forward(new[] { input }, output, null, Context), Throws.ArgumentException
                .With.Message.StartsWith("In Dense(2), the output overlaps the input:")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Forward(new[] { new Tensor(new Shape(3, 3)) }, dense.Weights.Value.Reshape(3, 2), null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the output overlaps the weights:"));
            Assert.That(dense.Weights.Value.ToArray(), Is.EqualTo(WeightValues));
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
            dense.Forward(new[] { input }, output, null, Context);

            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null, Context);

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
            dense.Forward(new[] { input }, output, null, Context);

            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null, Context);
            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, Gradients(dense), null, Context);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.EqualTo(new[] { 4, 1, -1.5f, 6, 4, 4 }));
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 3, 2 }));
            Assert.That(inputGradient.ToArray(), Is.EqualTo(new[] { 2, 2, 1, -1.5f, 1, 5.5f }));
        }

        [Test]
        public void Backward_SmallGradientsOfLargeBatch_SummedBeforeAdding()
        {
            // 16384 rows of 3e-8 sum to 0.00049152. Added row by row to 1, each of them would be lost in rounding
            var dense = new Dense(1);
            dense.Build(new[] { new Shape(1) });
            var input = new Tensor(new Shape(16384, 1));
            input.Fill(1);
            var output = new Tensor(new Shape(16384, 1));
            var outputGradient = new Tensor(new Shape(16384, 1));
            outputGradient.Fill(3e-8f);
            dense.Weights.Gradient.Fill(1);
            dense.Bias.Gradient.Fill(1);

            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, Gradients(dense), null, Context);

            Assert.That(dense.Weights.Gradient[0, 0], Is.EqualTo(1.0004915f).Within(3e-7f));
            Assert.That(dense.Bias.Gradient[0], Is.EqualTo(1.0004915f).Within(3e-7f));
        }

        [Test]
        public void Backward_BiasGradient_SummedInDouble()
        {
            // 1 and then 16383 rows of 3e-8: in float each 3e-8 added to 1 is lost, in double the sum is 1.0004915
            var dense = new Dense(1);
            dense.Build(new[] { new Shape(1) });
            var input = new Tensor(new Shape(16384, 1));
            var output = new Tensor(new Shape(16384, 1));
            var outputGradient = new Tensor(new Shape(16384, 1));
            outputGradient.Fill(3e-8f);
            outputGradient[0, 0] = 1;

            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, Gradients(dense), null, Context);

            Assert.That(dense.Bias.Gradient[0], Is.EqualTo(1.0004915f).Within(3e-7f));
        }

        [Test]
        public void Backward_NullGradients_NotComputed()
        {
            Dense dense = CreateDense();
            var input = new Tensor(new Shape(2, 3), Rows.AsSpan(0, 6));
            var output = new Tensor(new Shape(2, 2));
            var outputGradient = new Tensor(new Shape(2, 2), new[] { 1, -1, 0.5f, 2 });
            var inputGradient = new Tensor(new Shape(2, 3));
            dense.Forward(new[] { input }, output, null, Context);

            // A frozen weight: the pass gives no buffer for it; the gradient by the input is still computed
            dense.Backward(new[] { input }, output, outputGradient, new[] { inputGradient }, new[] { null, dense.Bias.Gradient }, null, Context);

            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.EqualTo(new[] { 1.5f, 1 }));
            Assert.That(inputGradient.ToArray(), Is.EqualTo(new[] { 2, 2, 1, -1.5f, 1, 5.5f }));

            // No gradient by the input: only the parameters
            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, new[] { dense.Weights.Gradient, null }, null, Context);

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
            dense.Forward(new[] { input }, output, null, Context);

            dense.Backward(new[] { input }, output, outputGradient, new Tensor?[] { null }, new[] { weights, bias }, null, Context);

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

            Assert.That(() => dense.Backward(inputs, output, new Tensor(new Shape(2, 3)), inputGradients, parameterGradients, null, Context),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("outputGradient"));
            Assert.That(() => dense.Backward(inputs, output, gradient, new Tensor?[] { new Tensor(new Shape(3, 2)) }, parameterGradients, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("The gradient of Dense(2) by the input must have the shape [2, 3]; it is [3, 2].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, new Tensor?[] { null, null }, parameterGradients, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("The number of gradients by the inputs of Dense(2) must be 1; it is 2.")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, new[] { dense.Bias.Gradient, null }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("The gradient of Dense(2) by the weights must have the shape [2, 3]; it is [2].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, new[] { null, new Tensor(new Shape(3)) }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("The gradient of Dense(2) by the biases must have the shape [2]; it is [3].")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, new[] { dense.Weights.Gradient }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("The number of gradients by the parameters of Dense(2) must be 2; it is 1.")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => dense.Backward(inputs, new Tensor(new Shape(3, 2)), gradient, inputGradients, parameterGradients, null, Context),
                Throws.ArgumentException.With.Property(nameof(ArgumentException.ParamName)).EqualTo("output"));
            Assert.That(() => dense.Backward(null!, output, gradient, inputGradients, parameterGradients, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, null!, gradient, inputGradients, parameterGradients, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, null!, inputGradients, parameterGradients, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, gradient, null!, parameterGradients, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, null!, null, Context), Throws.ArgumentNullException);
            Assert.That(() => dense.Backward(inputs, output, gradient, inputGradients, parameterGradients, null, null!), Throws.ArgumentNullException
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("context"));

            // Nothing was written before a check failed
            Assert.That(dense.Weights.Gradient.ToArray(), Is.All.Zero);
            Assert.That(dense.Bias.Gradient.ToArray(), Is.All.Zero);
        }

        [Test]
        public void Backward_BuffersOverlap_Throws()
        {
            var square = new Dense(2);
            square.Build(new[] { new Shape(2) });
            Tensor[] inputs = { new Tensor(new Shape(2, 2)) };
            var output = new Tensor(new Shape(2, 2));
            var gradient = new Tensor(new Shape(2, 2), new float[] { 1, 2, 3, 4 });

            Assert.That(() => square.Backward(inputs, output, gradient, new Tensor?[] { gradient }, new Tensor?[] { null, null }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the gradient by the input overlaps the gradient by the output:")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputGradients"));
            Assert.That(() => square.Backward(inputs, output, gradient, new Tensor?[] { inputs[0] }, new Tensor?[] { null, null }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the gradient by the input overlaps the input:"));
            Assert.That(() => square.Backward(inputs, output, gradient, new Tensor?[] { null }, new Tensor?[] { square.Weights.Value, null }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the gradient by the weights overlaps the weights:")
                    .And.Property(nameof(ArgumentException.ParamName)).EqualTo("parameterGradients"));
            Assert.That(() => square.Backward(inputs, output, gradient, new Tensor?[] { null }, new Tensor?[] { gradient, null }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the gradient by the weights overlaps the gradient by the output:"));

            Dense dense = CreateDense();
            var buffer = new Tensor(new Shape(8));
            Tensor weights = buffer.Slice(0, 6).Reshape(2, 3);   // elements 0-5
            Tensor bias = buffer.Slice(5, 2);                    // elements 5-6
            Assert.That(() => dense.Backward(new[] { new Tensor(new Shape(2, 3)) }, output, gradient, new Tensor?[] { null }, new[] { weights, bias }, null, Context),
                Throws.ArgumentException.With.Message.StartsWith("In Dense(2), the gradient by the biases overlaps the gradient by the weights:"));
            Assert.That(buffer.ToArray(), Is.All.Zero);
        }

        [Test]
        public void ParameterInitialize_XavierUniformWeights_ZeroBiases()
        {
            var dense = new Dense(4);
            dense.Build(new[] { new Shape(6) });
            dense.Bias.Value.Fill(7);
            var random = new RandomGenerator(42);
            var expected = new Tensor(new Shape(4, 6));
            var expectedRandom = new RandomGenerator(42);
            Initializer.XavierUniform().Initialize(expected, 6, 4, expectedRandom);

            foreach (Parameter parameter in dense.Parameters)
            {
                parameter.Initialize(random);
            }

            Assert.That(dense.Weights.Value.ToArray(), Is.EqualTo(expected.ToArray()));
            Assert.That(dense.Bias.Value.ToArray(), Is.All.Zero);
            // The biases took no random numbers
            Assert.That(random.NextUInt64(), Is.EqualTo(expectedRandom.NextUInt64()));
        }

        [Test]
        public void ParameterInitialize_OwnInitializers_FanInAndFanOut()
        {
            var weights = new RecordingInitializer();
            var bias = new RecordingInitializer();
            var dense = new Dense(4, weights, bias);
            dense.Build(new[] { new Shape(2, 6) });

            foreach (Parameter parameter in dense.Parameters)
            {
                parameter.Initialize(new RandomGenerator(1));
            }

            Assert.That(weights.Calls, Is.EqualTo(new[] { "[4, 6] 6 4" }));
            Assert.That(bias.Calls, Is.EqualTo(new[] { "[4] 6 4" }));
        }

        [Test]
        public void CreateState_Null_ChecksArguments()
        {
            Dense dense = CreateDense();

            Assert.That(dense.CreateState(new[] { new Shape(3) }, 8), Is.Null);
            Assert.That(dense.CreateState(new[] { new Shape(5, 3) }, 8), Is.Null);
            Assert.That(() => dense.CreateState(new[] { new Shape(3) }, 0), Throws.TypeOf<ArgumentOutOfRangeException>()
                .With.Property(nameof(ArgumentException.ParamName)).EqualTo("batchSize"));
            Assert.That(() => dense.CreateState(null!, 8), Throws.ArgumentNullException);
            Assert.That(() => dense.CreateState(new Shape[] { null! }, 8), Throws.ArgumentNullException);
            Assert.That(() => dense.CreateState(Array.Empty<Shape>(), 8), Throws.ArgumentException);
            Assert.That(() => dense.CreateState(new[] { new Shape(7) }, 8), Throws.ArgumentException
                .With.Message.StartsWith("Dense(2) was built for 3 inputs, so the last dimension of the input must be 3; the input is [7].")
                .And.Property(nameof(ArgumentException.ParamName)).EqualTo("inputShapes"));
        }

#if NET
        [Test]
        public void ForwardAndBackward_AllocateNothing()
        {
            var dense = new Dense(16);
            dense.Build(new[] { new Shape(32) });
            dense.Weights.Initialize(new RandomGenerator(5));
            Tensor[] inputs = { new Tensor(new Shape(8, 32)) };
            var output = new Tensor(new Shape(8, 16));
            var outputGradient = new Tensor(new Shape(8, 16));
            Tensor?[] inputGradients = { new Tensor(new Shape(8, 32)) };
            Tensor?[] parameterGradients = Gradients(dense);
            dense.Forward(inputs, output, null, Context);   // the methods are compiled before the measurement
            dense.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, null, Context);

            long before = GC.GetAllocatedBytesForCurrentThread();
            dense.Forward(inputs, output, null, Context);
            dense.Backward(inputs, output, outputGradient, inputGradients, parameterGradients, null, Context);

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
            dense.Forward(new[] { input }, output, null, Context);
            dense.Backward(new[] { input }, output, new Tensor(outputShape, gradient), new Tensor?[] { inputGradient }, Gradients(dense), null, Context);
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
