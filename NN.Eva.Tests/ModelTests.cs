using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Layers;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The graph, the model and the chain of layers (docs/GENERATIVE_PLAN.md, 2.1)
    /// </summary>
    public class ModelTests
    {
        [Test]
        public void Input_HasShape_NoLayer()
        {
            Node input = Graph.Input(new Shape(10));

            Assert.That(input.Shape, Is.EqualTo(new Shape(10)));
            Assert.That(input.IsInput, Is.True);
            Assert.That(input.Layer, Is.Null);
            Assert.That(input.Inputs, Is.Empty);
            Assert.That(input.ToString(), Is.EqualTo("Input [10]"));
            Assert.That(Graph.Input(Shape.Scalar).ToString(), Is.EqualTo("Input []"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => Graph.Input(null!))!.ParamName, Is.EqualTo("shape"));
        }

        [Test]
        public void Call_BuildsTheLayer_ReturnsItsNode()
        {
            Node input = Graph.Input(new Shape(3, 10));
            var dense = new Dense(40);
            var nodes = new[] { input };
            Node output = dense.Call(nodes);
            nodes[0] = Graph.Input(new Shape(1));

            Assert.That(dense.Inputs, Is.EqualTo(10), "built for the last dimension");
            Assert.That(output.Shape, Is.EqualTo(new Shape(3, 40)));
            Assert.That(output.Layer, Is.SameAs(dense));
            Assert.That(output.Inputs, Is.EqualTo(new[] { input }), "the array of the call is copied");
            Assert.That(output.IsInput, Is.False);
            Assert.That(output.ToString(), Is.EqualTo("Dense(40) [3, 40]"));
        }

        [Test]
        public void Call_WrongArguments_Throw()
        {
            Node input = Graph.Input(new Shape(3));
            Assert.That(Assert.Throws<ArgumentNullException>(() => ((ILayer)null!).Call(input))!.ParamName, Is.EqualTo("layer"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => new Dense(2).Call(null!))!.ParamName, Is.EqualTo("inputs"));
            Assert.That(
                () => new Dense(2).Call(),
                Throws.ArgumentException.With.Message.StartsWith("Dense(2) must be called on at least one node.").And.Property("ParamName").EqualTo("inputs"));
            Assert.That(
                () => new Sum().Call(input, null!),
                Throws.ArgumentNullException.With.Message.StartsWith("The node 1 of the call of Sum is null.").And.Property("ParamName").EqualTo("inputs"));
            Assert.That(
                () => new NullShape().Call(input),
                Throws.InvalidOperationException.With.Message.EqualTo("NullShape returned no shape of the output from Build: it must return the shape or throw."));
        }

        [Test]
        public void Call_WrongShape_NamesTheLayerAndBothShapes()
        {
            var dense = new Dense(2);
            dense.Call(Graph.Input(new Shape(3)));

            Assert.That(
                () => dense.Call(Graph.Input(new Shape(4))),
                Throws.ArgumentException.With.Message.StartsWith("Dense(2) was built for 3 inputs, so the last dimension of the input must be 3; the input is [4]."));
            Assert.That(
                () => new Sum().Call(Graph.Input(new Shape(3)), Graph.Input(new Shape(2, 3))),
                Throws.ArgumentException.With.Message.StartsWith("Sum needs inputs of one shape: [3] and [2, 3]."));
            Assert.That(
                () => new Dense(2).Call(Graph.Input(Shape.Scalar)),
                Throws.ArgumentException.With.Message.StartsWith("Dense(2) expects an example with the inputs as the last dimension; the example is a number []."));
        }

        [Test]
        public void Chain_NodesInOrder_ParametersOfTheLayers()
        {
            Node input = Graph.Input(new Shape(10));
            var first = new Dense(40);
            var second = new Dense(1);
            Node hidden = Activation.Tanh.Call(first.Call(input));
            Node output = second.Call(hidden);
            Graph.Input(new Shape(10));
            new Dense(5).Call(input);

            Model model = Model.Create(input, output, seed: 1);

            Assert.That(model.Inputs, Is.EqualTo(new[] { input }));
            Assert.That(model.Outputs, Is.EqualTo(new[] { output }));
            Assert.That(model.Nodes.Select(node => node.ToString()), Is.EqualTo(new[] { "Input [10]", "Dense(40) [40]", "Tanh [40]", "Dense(1) [1]" }),
                "the nodes that the output does not need are not in the model");
            Assert.That(model.Parameters, Is.EqualTo(new[] { first.Weights, first.Bias, second.Weights, second.Bias }));
            Assert.That(model.ParameterCount, Is.EqualTo((10 * 40) + 40 + (40 * 1) + 1));
            Assert.That(model.ToString(), Is.EqualTo("Model (1 input, 1 output, 3 layers, 481 parameters)"));
        }

        [TestCase(new[] { 784, 256, 128, 10 })]
        [TestCase(new[] { 2, 4, 1 })]
        [TestCase(new[] { 1, 1 })]
        public void ParameterCount_MatchesFormula(int[] sizes)
        {
            var builder = new ModelBuilder(sizes[0]);
            long expected = 0;
            for (int layer = 1; layer < sizes.Length; layer++)
            {
                builder.Dense(sizes[layer], Activation.Relu);
                expected += ((long)sizes[layer - 1] * sizes[layer]) + sizes[layer];
            }

            Model model = builder.Build(seed: 3);

            Assert.That(model.ParameterCount, Is.EqualTo(expected));
            Assert.That(model.Parameters.Sum(parameter => (long)parameter.Shape.ElementCount), Is.EqualTo(expected));
        }

        [Test]
        public void Branches_TwoHeads_AndDiamond()
        {
            // Two heads over a shared hidden layer, as the encoder of a VAE: two outputs
            Node input = Graph.Input(new Shape(6));
            Node hidden = Activation.Tanh.Call(new Dense(8).Call(input));
            Node mean = new Dense(2).Call(hidden);
            Node logVariance = new Dense(2).Call(hidden);
            Model encoder = Model.Create(new[] { input }, new[] { mean, logVariance }, seed: 1);

            Assert.That(encoder.Nodes, Is.EqualTo(new[] { input, hidden.Inputs[0], hidden, mean, logVariance }));
            Assert.That(encoder.Outputs, Is.EqualTo(new[] { mean, logVariance }));
            Assert.That(encoder.ParameterCount, Is.EqualTo((6 * 8) + 8 + (2 * ((8 * 2) + 2))));

            // A diamond: two branches joined by a layer with two inputs. The order: a depth-first walk from the output
            Node left = new Dense(4).Call(input);
            Node right = new Dense(4).Call(input);
            Node joined = new Sum().Call(left, right);
            Node output = new Dense(1).Call(joined);
            Model diamond = Model.Create(input, output, seed: 1);

            Assert.That(diamond.Nodes, Is.EqualTo(new[] { input, left, right, joined, output }));
            Assert.That(diamond.ParameterCount, Is.EqualTo((2 * ((6 * 4) + 4)) + (4 * 1) + 1));
        }

        [Test]
        public void OutputOfAnotherOutput_BeforeIt()
        {
            Node input = Graph.Input(new Shape(3));
            Node hidden = new Dense(2).Call(input);
            Node output = Activation.Tanh.Call(hidden);

            Model model = Model.Create(new[] { input }, new[] { output, hidden }, seed: 1);

            Assert.That(model.Nodes, Is.EqualTo(new[] { input, hidden, output }));
            Assert.That(model.Outputs, Is.EqualTo(new[] { output, hidden }));
            Assert.That(model.ToString(), Is.EqualTo("Model (1 input, 2 outputs, 2 layers, 8 parameters)"));

            var single = new Parameter("scale", new Shape(1));
            Assert.That(Model.Create(input, new Tied(single).Call(input)).ToString(), Is.EqualTo("Model (1 input, 1 output, 1 layer, 1 parameter)"));
        }

        [Test]
        public void TwoInputs_InTheGivenOrder()
        {
            Node first = Graph.Input(new Shape(3));
            Node second = Graph.Input(new Shape(5));
            Node output = new Sum().Call(new Dense(4).Call(first), new Dense(4).Call(second));

            Model model = Model.Create(new[] { second, first }, new[] { output }, seed: 1);

            Assert.That(model.Inputs, Is.EqualTo(new[] { second, first }));
            Assert.That(model.Nodes.Take(2), Is.EqualTo(new[] { second, first }));
            Assert.That(model.Nodes.Skip(2).Select(node => node.ToString()), Is.EqualTo(new[] { "Dense(4) [4]", "Dense(4) [4]", "Sum [4]" }));
            Assert.That(model.Nodes[2].Inputs, Is.EqualTo(new[] { first }), "the walk goes through the inputs of a node in their order");
            Assert.That(model.ToString(), Is.EqualTo("Model (2 inputs, 1 output, 3 layers, 40 parameters)"));
        }

        [Test]
        public void SameSeed_SameWeights_OtherSeed_Others()
        {
            float[] Weights(long seed)
            {
                Model model = new ModelBuilder(5).Dense(7, Activation.Tanh).Dense(3).Build(seed);
                return model.Parameters.SelectMany(parameter => parameter.Value.ToArray()).ToArray();
            }

            float[] first = Weights(42);
            Assert.That(Weights(42), Is.EqualTo(first));
            Assert.That(Weights(43), Is.Not.EqualTo(first));
            Assert.That(first.Skip(5 * 7).Take(7), Is.All.Zero, "the biases are zeros");
        }

        [Test]
        public void SameWeights_OnEveryPlatform()
        {
            // The hash of the bits of all the weights: the same on .NET and .NET Framework, x64 and x86
            Model model = new ModelBuilder(new Shape(2, 16))
                .Dense(32, Activation.Relu, Initializer.HeNormal())
                .Dense(8, Activation.Tanh)
                .Build(seed: 2026);

            long hash = 17;
            foreach (Parameter parameter in model.Parameters)
            {
                foreach (float value in parameter.Value.ToArray())
                {
                    hash = unchecked((hash * 31) + BitConverter.ToInt32(BitConverter.GetBytes(value), 0));
                }
            }

            Assert.That(hash, Is.EqualTo(4602801654702873849L));
        }

        [Test]
        public void Initialization_StreamOfEachParameter()
        {
            // Another initializer of the first layer and a new layer at the end do not change the second layer
            Model Build(Initializer firstWeights, bool extraLayer)
            {
                var builder = new ModelBuilder(4).Dense(6, Activation.Tanh, firstWeights).Dense(5, Activation.Tanh);
                if (extraLayer)
                {
                    builder.Dense(2);
                }

                return builder.Build(seed: 9);
            }

            Model model = Build(Initializer.XavierUniform(), extraLayer: false);
            Model zeros = Build(Initializer.Zeros, extraLayer: false);
            Model longer = Build(Initializer.XavierUniform(), extraLayer: true);

            Assert.That(zeros.Parameters[0].Value.ToArray(), Is.All.Zero);
            Assert.That(zeros.Parameters[2].Value.ToArray(), Is.EqualTo(model.Parameters[2].Value.ToArray()));
            Assert.That(longer.Parameters[0].Value.ToArray(), Is.EqualTo(model.Parameters[0].Value.ToArray()));
            Assert.That(longer.Parameters[2].Value.ToArray(), Is.EqualTo(model.Parameters[2].Value.ToArray()));
            Assert.That(model.Parameters[2].Value.ToArray(), Is.Not.EqualTo(model.Parameters[0].Value.ToArray().Take(30)),
                "the parameters have different streams");
        }

        [Test]
        public void Initialize_SetsTheValuesAgain_KeepsTheGradients()
        {
            Model model = new ModelBuilder(3).Dense(4).Build(seed: 5);
            float[] values = model.Parameters[0].Value.ToArray();
            model.Parameters[0].Value.Fill(7);
            model.Parameters[0].Gradient.Fill(2);

            model.Initialize(5);

            Assert.That(model.Parameters[0].Value.ToArray(), Is.EqualTo(values));
            Assert.That(model.Parameters[0].Gradient.ToArray(), Is.All.EqualTo(2));
        }

        [Test]
        public void SharedLayer_ParametersOnce_CreateWithoutSeedKeepsValues()
        {
            // The decoder of a VAE: one layer on the output of the encoder and on its own input for sampling
            Node input = Graph.Input(new Shape(6));
            Node code = new Dense(2).Call(input);
            var decoder = new Dense(6);
            Node reconstruction = decoder.Call(code);
            Model autoencoder = Model.Create(input, reconstruction, seed: 1);

            Node sample = Graph.Input(new Shape(2));
            Node generated = decoder.Call(sample);
            float[] trained = decoder.Weights.Value.ToArray();
            Model sampler = Model.Create(sample, generated);

            Assert.That(decoder.Weights.Value.ToArray(), Is.EqualTo(trained), "Create without a seed keeps the values");
            Assert.That(sampler.Parameters, Is.EqualTo(new[] { decoder.Weights, decoder.Bias }));
            Assert.That(autoencoder.Parameters.Count, Is.EqualTo(4));

            Model.Create(sample, generated, seed: 2);
            Assert.That(decoder.Weights.Value.ToArray(), Is.Not.EqualTo(trained), "Create with a seed initializes the shared layer too");

            // One layer on two nodes of one model: its parameters are listed once
            Node twice = decoder.Call(new Dense(2).Call(decoder.Call(code)));
            Model siamese = Model.Create(input, twice, seed: 1);
            Assert.That(siamese.Parameters.Count(parameter => parameter == decoder.Weights), Is.EqualTo(1));
            Assert.That(siamese.ParameterCount, Is.EqualTo(((6 * 2) + 2) + ((2 * 6) + 6) + ((6 * 2) + 2)));
        }

        [Test]
        public void ParameterOfAnotherLayer_ListedOnce()
        {
            Node input = Graph.Input(new Shape(4));
            var dense = new Dense(4);
            Node hidden = dense.Call(input);
            Node output = new Tied(dense.Weights).Call(hidden);

            Model model = Model.Create(input, output, seed: 1);

            Assert.That(model.Parameters, Is.EqualTo(new[] { dense.Weights, dense.Bias }));
            Assert.That(model.Summary(), Does.Contain("Tied(weights)  1       [4]    0"));
        }

        [Test]
        public void Create_WrongInputsAndOutputs_Throw()
        {
            Node input = Graph.Input(new Shape(3));
            Node other = Graph.Input(new Shape(3));
            Node hidden = new Dense(2).Call(input);
            Node output = new Dense(1).Call(hidden);
            Node both = new Sum().Call(new Dense(2).Call(input), new Dense(2).Call(other));

            Assert.That(Assert.Throws<ArgumentNullException>(() => Model.Create((Node)null!, output, 1))!.ParamName, Is.EqualTo("input"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => Model.Create(input, (Node)null!, 1))!.ParamName, Is.EqualTo("output"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => Model.Create(null!, new[] { output }, 1))!.ParamName, Is.EqualTo("inputs"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => Model.Create(new[] { input }, null!, 1))!.ParamName, Is.EqualTo("outputs"));
            Expect(() => Model.Create(Array.Empty<Node>(), new[] { output }), "inputs", "A model has at least one input.");
            Expect(() => Model.Create(new[] { input }, Array.Empty<Node>()), "outputs", "A model has at least one output.");
            Assert.That(
                () => Model.Create(new[] { input, null! }, new[] { output }),
                Throws.ArgumentNullException.With.Message.StartsWith("The input 1 of the model is null.").And.Property("ParamName").EqualTo("inputs"));
            Assert.That(
                () => Model.Create(new[] { input }, new Node[] { null! }),
                Throws.ArgumentNullException.With.Message.StartsWith("The output 0 of the model is null.").And.Property("ParamName").EqualTo("outputs"));
            Expect(() => Model.Create(hidden, output), "inputs", "The input 0 of the model is the node Dense(2) [2] of a layer: the inputs are the nodes of Graph.Input.");
            Expect(() => Model.Create(new[] { input, input }, new[] { output }), "inputs", "The inputs 0 and 1 of the model are the same node Input [3].");
            Expect(() => Model.Create(input, input), "outputs", "The output 0 of the model is the input node Input [3]: an output is the node of a layer.");
            Expect(() => Model.Create(new[] { input }, new[] { hidden, output, hidden }), "outputs", "The outputs 0 and 2 of the model are the same node Dense(2) [2].");
            Expect(() => Model.Create(new[] { input }, new[] { output, both }), "outputs",
                "The output 1 of the model depends on the input of the graph Input [3] that is not an input of the model.");
            Expect(() => Model.Create(new[] { input, other }, new[] { output }), "inputs", "The input 1 [3] of the model is not used by its outputs.");
            Expect(() => Model.Create(input, new NullParameter().Call(hidden)), "outputs", "The parameter 0 of NullParameter is null.");
        }

        [Test]
        public void DeepChain_NoStackOverflow()
        {
            Node input = Graph.Input(new Shape(2));
            Node node = input;
            for (int layer = 0; layer < 100_000; layer++)
            {
                node = Activation.Tanh.Call(node);
            }

            Model model = Model.Create(input, node, seed: 1);
            Assert.That(model.Nodes.Count, Is.EqualTo(100_001));
            Assert.That(model.Nodes[100_000], Is.SameAs(node));
        }

        [Test]
        public void Summary_Table()
        {
            Node input = Graph.Input(new Shape(6));
            var shared = new Dense(4);
            Node left = shared.Call(input);
            Node right = Activation.Tanh.Call(shared.Call(input));
            Node output = new Dense(1).Call(new Sum().Call(left, right));
            Node extra = new Dense(2).Call(left);
            Model model = Model.Create(new[] { input }, new[] { output, extra }, seed: 1);
            model.Parameters[4].Frozen = true; // the weights of Dense(2)

            string[] expected =
            {
                "#  Layer     Inputs  Shape  Parameters",
                "0  Input     -       [6]    0",
                "1  Dense(4)  0       [4]    28",
                "2  Dense(4)  0       [4]    0",
                "3  Tanh      2       [4]    0",
                "4  Sum       1, 3    [4]    0",
                "5  Dense(1)  4       [1]    5",
                "6  Dense(2)  1       [2]    10",
                "Outputs: 5, 6",
                "Parameters: 43 (trained 35, frozen 8, buffers 0)",
            };
            Assert.That(model.Summary(), Is.EqualTo(string.Join(Environment.NewLine, expected)));
        }

        [Test]
        public void Summary_Buffers()
        {
            Node input = Graph.Input(new Shape(3));
            Model model = Model.Create(input, new WithBuffer().Call(input), seed: 1);
            Assert.That(model.Summary(), Does.EndWith("Parameters: 3 (trained 0, frozen 0, buffers 3)"));
        }

        [Test]
        public void ModelBuilder_SketchOfImprovements()
        {
            // docs/IMPROVEMENTS.md, 5.1
            var model = new ModelBuilder(inputSize: 10)
                .Dense(40, Activation.Tanh)
                .Dense(80, Activation.Tanh)
                .Dense(1, Activation.Linear)
                .Build(seed: 42);

            Assert.That(model.Nodes.Select(node => node.ToString()), Is.EqualTo(new[]
            {
                "Input [10]", "Dense(40) [40]", "Tanh [40]", "Dense(80) [80]", "Tanh [80]", "Dense(1) [1]",
            }), "Linear adds no node");
            Assert.That(model.ParameterCount, Is.EqualTo((10 * 40) + 40 + (40 * 80) + 80 + 80 + 1));
        }

        [Test]
        public void ModelBuilder_LayersAndInitializers()
        {
            var builder = new ModelBuilder(new Shape(5, 3)).Dense(4, Activation.Relu, Initializer.HeUniform()).Append(Activation.Softmax()).Dense(2);
            Assert.That(builder.OutputShape, Is.EqualTo(new Shape(5, 2)));

            Model model = builder.Build(seed: 1);
            Assert.That(model.Nodes.Select(node => node.Layer?.ToString()), Is.EqualTo(new[] { null, "Dense(4)", "Relu", "Softmax", "Dense(2)" }));
            Assert.That(((Dense)model.Nodes[1].Layer!).WeightInitializer, Is.SameAs(Initializer.HeUniform()));
            Assert.That(((Dense)model.Nodes[4].Layer!).WeightInitializer, Is.SameAs(Initializer.XavierUniform()));

            float[] first = model.Parameters[0].Value.ToArray();
            model.Parameters[0].Value.Fill(1);
            Model again = builder.Build(seed: 1);
            Assert.That(again.Parameters, Is.EqualTo(model.Parameters), "the same layers");
            Assert.That(again.Parameters[0].Value.ToArray(), Is.EqualTo(first), "initialized again");
        }

        [Test]
        public void ModelBuilder_Errors_LeaveTheChain()
        {
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => _ = new ModelBuilder(0))!.ParamName, Is.EqualTo("inputSize"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => _ = new ModelBuilder(null!))!.ParamName, Is.EqualTo("inputShape"));

            var builder = new ModelBuilder(Shape.Scalar);
            Assert.That(() => builder.Build(1), Throws.InvalidOperationException.With.Message.EqualTo("The chain has no layers: add one before Build."));
            Assert.That(() => builder.Dense(3, Activation.Tanh), Throws.ArgumentException.With.Message.StartsWith("Dense(3) expects an example"));
            Assert.That(builder.OutputShape, Is.EqualTo(Shape.Scalar));
            Assert.That(() => builder.Append(Activation.Softmax()), Throws.ArgumentException.With.Message.StartsWith("Softmax works over the last dimension"));

            builder.Append(Activation.Tanh);
            Assert.That(builder.Build(1).Nodes.Count, Is.EqualTo(2));
            Assert.That(Assert.Throws<ArgumentNullException>(() => builder.Append(null!))!.ParamName, Is.EqualTo("layer"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => new ModelBuilder(2).Dense(1, null!))!.ParamName, Is.EqualTo("activation"));
            Assert.That(Assert.Throws<ArgumentNullException>(() => new ModelBuilder(2).Dense(1, Activation.Tanh, null!))!.ParamName, Is.EqualTo("weightInitializer"));
            Assert.That(Assert.Throws<ArgumentOutOfRangeException>(() => new ModelBuilder(2).Dense(0))!.ParamName, Is.EqualTo("units"));
        }

        private static void Expect(Action code, string paramName, string message)
        {
            Assert.That(code, Throws.ArgumentException.With.Message.StartsWith(message).And.Property("ParamName").EqualTo(paramName));
        }

        /// <summary>
        /// A layer of the tests: only the building, with the given parameters
        /// </summary>
        private abstract class BuildOnly : ILayer
        {
            public virtual IReadOnlyList<Parameter> Parameters { get; } = Array.Empty<Parameter>();

            public abstract Shape Build(IReadOnlyList<Shape> inputShapes);

            public LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize) => throw new NotSupportedException();

            public void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context) => throw new NotSupportedException();

            public void Backward(
                IReadOnlyList<Tensor> inputs,
                Tensor output,
                Tensor outputGradient,
                IReadOnlyList<Tensor?> inputGradients,
                IReadOnlyList<Tensor?> parameterGradients,
                LayerState? state,
                PassContext context) => throw new NotSupportedException();

            public override string ToString() => GetType().Name;
        }

        /// <summary>
        /// Two inputs of one shape, the output of that shape
        /// </summary>
        private sealed class Sum : BuildOnly
        {
            public override Shape Build(IReadOnlyList<Shape> inputShapes)
            {
                if (inputShapes.Count != 2 || inputShapes[0] != inputShapes[1])
                {
                    throw new ArgumentException($"Sum needs inputs of one shape: {string.Join(" and ", inputShapes)}.", nameof(inputShapes));
                }

                return inputShapes[0];
            }
        }

        private sealed class NullShape : BuildOnly
        {
            public override Shape Build(IReadOnlyList<Shape> inputShapes) => null!;
        }

        private sealed class NullParameter : BuildOnly
        {
            public override IReadOnlyList<Parameter> Parameters { get; } = new Parameter[] { null! };

            public override Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];
        }

        /// <summary>
        /// Lists a parameter of another layer, as the output layer of GPT the matrix of the embedding
        /// </summary>
        private sealed class Tied : BuildOnly
        {
            private readonly Parameter _parameter;

            public Tied(Parameter parameter)
            {
                _parameter = parameter;
                Parameters = new[] { parameter };
            }

            public override IReadOnlyList<Parameter> Parameters { get; }

            public override Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];

            public override string ToString() => $"Tied({_parameter.Name})";
        }

        private sealed class WithBuffer : BuildOnly
        {
            public override IReadOnlyList<Parameter> Parameters { get; } =
                new[] { new Parameter("mean", new Shape(3), Initializer.Zeros, 1, 1, trainable: false) };

            public override Shape Build(IReadOnlyList<Shape> inputShapes) => inputShapes[0];
        }
    }
}
