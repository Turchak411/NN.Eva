using System;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using NN.Eva.Layers;

namespace NN.Eva
{
    /// <summary>
    /// Model: the inputs and the outputs of a graph of layers (<see cref="Graph"/>), its nodes in the order of computation
    /// and its parameters. A chain of layers is built by <see cref="ModelBuilder"/>
    /// </summary>
    /// <remarks>
    /// <para>
    /// The nodes are in a topological order: the inputs of the model first, in their order, then each node after its
    /// inputs. The order is fixed: a depth-first walk from the outputs in their order, through the inputs of each node in
    /// their order. It does not depend on hashes or on the order of the creation of the nodes.
    /// </para>
    /// <para>
    /// The parameters are the parameters of the layers of the nodes in this order, each at most once: a layer on several
    /// nodes and a parameter of several layers are listed once (docs/GENERATIVE_PLAN.md, 2.4).
    /// </para>
    /// <para>
    /// Initialization (<see cref="Initialize"/>): the parameter number i gets its own stream of random numbers
    /// <c>DeriveSeed(seed, purpose, i)</c>. So the values of a parameter do not depend on the initializers and the sizes of
    /// the others: a new layer at the end, or another initializer or size of one layer, does not change the other
    /// parameters. A layer inserted in the middle shifts the numbers of the parameters after it.
    /// </para>
    /// </remarks>
    public sealed class Model
    {
        // The key of the streams of the initialization (RandomGenerator.DeriveSeed)
        private const long InitializationPurpose = 0x3C8B_61F2_A9D4_0E57;

        private static readonly string[] SummaryHeader = { "#", "Layer", "Inputs", "Shape", "Parameters" };

        private Model(Node[] inputs, Node[] outputs, Node[] nodes, Parameter[] parameters)
        {
            Inputs = Array.AsReadOnly(inputs);
            Outputs = Array.AsReadOnly(outputs);
            Nodes = Array.AsReadOnly(nodes);
            Parameters = Array.AsReadOnly(parameters);

            long count = 0;
            foreach (Parameter parameter in parameters)
            {
                count += parameter.Shape.ElementCount;
            }

            ParameterCount = count;
        }

        /// <summary>
        /// The inputs of the model: nodes of <see cref="Graph.Input"/>, in the order of the values of a pass
        /// </summary>
        public IReadOnlyList<Node> Inputs { get; }

        /// <summary>
        /// The outputs of the model, in the order of the values of a pass
        /// </summary>
        public IReadOnlyList<Node> Outputs { get; }

        /// <summary>
        /// All the nodes that the outputs need, in the order of computation: the inputs first, then each node after
        /// its inputs
        /// </summary>
        public IReadOnlyList<Node> Nodes { get; }

        /// <summary>
        /// The parameters of the layers, each once, in the order of the nodes and of <see cref="ILayer.Parameters"/>:
        /// the trainable ones and the buffers. An optimizer takes this list (<see cref="Optimizers.IOptimizer.Step"/>)
        /// </summary>
        public IReadOnlyList<Parameter> Parameters { get; }

        /// <summary>
        /// The number of the elements of all <see cref="Parameters"/>, the buffers too
        /// </summary>
        public long ParameterCount { get; }

        /// <summary>
        /// The model with one input and one output, with the parameters initialized from <paramref name="seed"/>
        /// </summary>
        /// <param name="input">The input of the model</param>
        /// <param name="output">The output of the model</param>
        /// <param name="seed">The seed of the initialization: the same seed gives the same values</param>
        /// <exception cref="ArgumentNullException"><paramref name="input"/> or <paramref name="output"/> is null</exception>
        /// <exception cref="ArgumentException">The graph does not fit the input and the output (see
        /// <see cref="Create(IReadOnlyList{Node}, IReadOnlyList{Node}, long)"/>)</exception>
        public static Model Create(Node input, Node output, long seed)
        {
            Model model = Assemble(Single(input, nameof(input)), Single(output, nameof(output)));
            model.Initialize(seed);
            return model;
        }

        /// <summary>
        /// The model with the inputs and the outputs, with the parameters initialized from <paramref name="seed"/>.
        /// All the parameters are initialized, also those of the layers of other models: a model over trained layers is
        /// made by <see cref="CreateKeepingValues(IReadOnlyList{Node}, IReadOnlyList{Node})"/>
        /// </summary>
        /// <param name="inputs">The inputs of the model: different nodes of <see cref="Graph.Input"/>, each used by
        /// the outputs</param>
        /// <param name="outputs">The outputs of the model: different nodes of layers that depend only on
        /// <paramref name="inputs"/></param>
        /// <param name="seed">The seed of the initialization: the same seed gives the same values</param>
        /// <exception cref="ArgumentNullException"><paramref name="inputs"/>, <paramref name="outputs"/> or a node is null</exception>
        /// <exception cref="ArgumentException">No inputs or no outputs; an input is not a node of <see cref="Graph.Input"/>
        /// or is listed twice; an output is an input or is listed twice; an output depends on an input of the graph that is
        /// not in <paramref name="inputs"/>; an input is not used by the outputs; a layer lists a null parameter</exception>
        public static Model Create(IReadOnlyList<Node> inputs, IReadOnlyList<Node> outputs, long seed)
        {
            Model model = Assemble(inputs, outputs);
            model.Initialize(seed);
            return model;
        }

        /// <summary>
        /// The model with one input and one output over layers whose values must not change
        /// (see <see cref="CreateKeepingValues(IReadOnlyList{Node}, IReadOnlyList{Node})"/>)
        /// </summary>
        /// <param name="input">The input of the model</param>
        /// <param name="output">The output of the model</param>
        /// <exception cref="ArgumentNullException"><paramref name="input"/> or <paramref name="output"/> is null</exception>
        /// <exception cref="ArgumentException">The graph does not fit the input and the output (see
        /// <see cref="Create(IReadOnlyList{Node}, IReadOnlyList{Node}, long)"/>)</exception>
        public static Model CreateKeepingValues(Node input, Node output)
        {
            return Assemble(Single(input, nameof(input)), Single(output, nameof(output)));
        }

        /// <summary>
        /// The model with the inputs and the outputs that does not initialize the parameters: they keep their values.
        /// For a model over the trained layers of another model, for example the decoder of a VAE for sampling
        /// (docs/GENERATIVE_PLAN.md, 6.3). The parameters of new layers are zeros, and a network of zeros does not learn:
        /// a model of new layers is made by <see cref="Create(IReadOnlyList{Node}, IReadOnlyList{Node}, long)"/>, or its
        /// parameters are initialized by <see cref="Initialize"/>
        /// </summary>
        /// <param name="inputs">The inputs of the model</param>
        /// <param name="outputs">The outputs of the model</param>
        /// <exception cref="ArgumentNullException"><paramref name="inputs"/>, <paramref name="outputs"/> or a node is null</exception>
        /// <exception cref="ArgumentException">The graph does not fit the inputs and the outputs (see
        /// <see cref="Create(IReadOnlyList{Node}, IReadOnlyList{Node}, long)"/>)</exception>
        public static Model CreateKeepingValues(IReadOnlyList<Node> inputs, IReadOnlyList<Node> outputs)
        {
            return Assemble(inputs, outputs);
        }

        private static Model Assemble(IReadOnlyList<Node> inputs, IReadOnlyList<Node> outputs)
        {
            Node[] inputArray = CheckNodes(inputs, nameof(inputs), "input");
            Node[] outputArray = CheckNodes(outputs, nameof(outputs), "output");

            var inputIndices = new Dictionary<Node, int>();
            for (int index = 0; index < inputArray.Length; index++)
            {
                Node input = inputArray[index];
                if (!input.IsInput)
                {
                    throw new ArgumentException(
                        $"The input {index} of the model is the node {input} of a layer: the inputs are the nodes of Graph.Input.", nameof(inputs));
                }

                if (inputIndices.TryGetValue(input, out int first))
                {
                    throw new ArgumentException($"The inputs {first} and {index} of the model are the same node {input}.", nameof(inputs));
                }

                inputIndices.Add(input, index);
            }

            for (int index = 0; index < outputArray.Length; index++)
            {
                if (outputArray[index].IsInput)
                {
                    throw new ArgumentException(
                        $"The output {index} of the model is the input node {outputArray[index]}: an output is the node of a layer.", nameof(outputs));
                }

                int first = Array.IndexOf(outputArray, outputArray[index]);
                if (first < index)
                {
                    throw new ArgumentException($"The outputs {first} and {index} of the model are the same node {outputArray[index]}.", nameof(outputs));
                }
            }

            List<Node> layerNodes = Sort(outputArray, inputIndices, out bool[] used);
            for (int index = 0; index < used.Length; index++)
            {
                if (!used[index])
                {
                    throw new ArgumentException($"The input {index} {inputArray[index].Shape} of the model is not used by its outputs.", nameof(inputs));
                }
            }

            var nodes = new Node[inputArray.Length + layerNodes.Count];
            inputArray.CopyTo(nodes, 0);
            layerNodes.CopyTo(nodes, inputArray.Length);
            return new Model(inputArray, outputArray, nodes, CollectParameters(layerNodes, nameof(outputs)));
        }

        /// <summary>
        /// Sets the values of all <see cref="Parameters"/> by their initializers: the parameter number i from the stream
        /// <c>DeriveSeed(seed, purpose, i)</c> (see <see cref="Model"/>). The same seed gives the same values on every
        /// platform where <see cref="RandomGenerator"/> gives the same numbers. The gradients do not change
        /// </summary>
        /// <param name="seed">The seed of the initialization</param>
        public void Initialize(long seed)
        {
            var random = new RandomGenerator(0);
            for (int index = 0; index < Parameters.Count; index++)
            {
                random.Reset(RandomGenerator.DeriveSeed(seed, InitializationPurpose, index));
                Parameters[index].Initialize(random);
            }
        }

        /// <summary>
        /// A table of the nodes in the order of computation: the number, the layer, the numbers of the input nodes,
        /// the shape of one example and the number of the elements of the parameters that first appear at the node;
        /// then the outputs and the number of the parameters: trained, frozen and buffers. A layer with parameters on
        /// several nodes is marked at the next ones, for example "Dense(4) (shared with 1)"; an activation has no
        /// parameters and is not marked
        /// </summary>
        public string Summary()
        {
            var indices = new Dictionary<Node, int>();
            var seen = new HashSet<Parameter>();
            var layerNodes = new Dictionary<ILayer, int>(ReferenceComparer.Instance);
            var rows = new List<string[]> { SummaryHeader };
            for (int index = 0; index < Nodes.Count; index++)
            {
                Node node = Nodes[index];
                indices.Add(node, index);
                var inputs = new List<string>();
                foreach (Node input in node.Inputs)
                {
                    inputs.Add(Format(indices[input]));
                }

                long count = 0;
                string name = "Input";
                if (node.Layer != null)
                {
                    name = node.Layer.ToString() ?? string.Empty;
                    if (node.Layer.Parameters.Count > 0)
                    {
                        if (layerNodes.TryGetValue(node.Layer, out int first))
                        {
                            name += " (shared with " + Format(first) + ")";
                        }
                        else
                        {
                            layerNodes.Add(node.Layer, index);
                        }
                    }

                    foreach (Parameter parameter in node.Layer.Parameters)
                    {
                        if (seen.Add(parameter))
                        {
                            count += parameter.Shape.ElementCount;
                        }
                    }
                }

                rows.Add(new[]
                {
                    Format(index),
                    name,
                    inputs.Count == 0 ? "-" : string.Join(", ", inputs),
                    node.Shape.ToString(),
                    Format(count),
                });
            }

            var widths = new int[rows[0].Length];
            foreach (string[] row in rows)
            {
                for (int column = 0; column < row.Length; column++)
                {
                    widths[column] = Math.Max(widths[column], row[column].Length);
                }
            }

            var text = new StringBuilder();
            foreach (string[] row in rows)
            {
                for (int column = 0; column < row.Length - 1; column++)
                {
                    text.Append(row[column].PadRight(widths[column])).Append("  ");
                }

                text.AppendLine(row[row.Length - 1]);
            }

            var outputs = new List<string>();
            foreach (Node output in Outputs)
            {
                outputs.Add(Format(indices[output]));
            }

            long trained = 0;
            long frozen = 0;
            long buffers = 0;
            foreach (Parameter parameter in Parameters)
            {
                if (!parameter.Trainable)
                {
                    buffers += parameter.Shape.ElementCount;
                }
                else if (parameter.Frozen)
                {
                    frozen += parameter.Shape.ElementCount;
                }
                else
                {
                    trained += parameter.Shape.ElementCount;
                }
            }

            text.Append("Outputs: ").AppendLine(string.Join(", ", outputs));
            text.Append(string.Format(
                CultureInfo.InvariantCulture,
                "Parameters: {0} (trained {1}, frozen {2}, buffers {3})",
                ParameterCount,
                trained,
                frozen,
                buffers));
            return text.ToString();
        }

        /// <summary>
        /// The numbers of the inputs, the outputs, all the nodes (<see cref="Nodes"/>, the rows of <see cref="Summary"/>)
        /// and the parameters, for example "Model (1 input, 1 output, 6 nodes, 3801 parameters)" for the chain
        /// 10 → Dense(40) → Tanh → Dense(80) → Tanh → Dense(1)
        /// </summary>
        public override string ToString()
        {
            return string.Format(
                CultureInfo.InvariantCulture,
                "Model ({0} input{1}, {2} output{3}, {4} nodes, {5} parameter{6})",
                Inputs.Count,
                Inputs.Count == 1 ? string.Empty : "s",
                Outputs.Count,
                Outputs.Count == 1 ? string.Empty : "s",
                Nodes.Count,
                ParameterCount,
                ParameterCount == 1 ? string.Empty : "s");
        }

        private static string Format(long value)
        {
            return value.ToString(CultureInfo.InvariantCulture);
        }

        private static Node[] Single(Node node, string paramName)
        {
            return new[] { node ?? throw new ArgumentNullException(paramName) };
        }

        private static Node[] CheckNodes(IReadOnlyList<Node> nodes, string paramName, string what)
        {
            if (nodes == null)
            {
                throw new ArgumentNullException(paramName);
            }

            if (nodes.Count == 0)
            {
                throw new ArgumentException($"A model has at least one {what}.", paramName);
            }

            var array = new Node[nodes.Count];
            for (int index = 0; index < array.Length; index++)
            {
                array[index] = nodes[index] ?? throw new ArgumentNullException(paramName, $"The {what} {index} of the model is null.");
            }

            return array;
        }

        /// <summary>
        /// The nodes of the layers that the outputs need, in the topological order of a depth-first walk without recursion:
        /// a deep model does not overflow the stack. Marks the used inputs; throws on an input of the graph that is not
        /// an input of the model
        /// </summary>
        private static List<Node> Sort(Node[] outputs, Dictionary<Node, int> inputIndices, out bool[] used)
        {
            used = new bool[inputIndices.Count];
            var order = new List<Node>();
            var visited = new HashSet<Node>();
            var stack = new Stack<(Node Node, int NextInput)>();
            for (int index = 0; index < outputs.Length; index++)
            {
                if (!visited.Add(outputs[index]))
                {
                    continue;
                }

                stack.Push((outputs[index], 0));
                while (stack.Count > 0)
                {
                    (Node node, int next) = stack.Pop();
                    if (next < node.Inputs.Count)
                    {
                        stack.Push((node, next + 1));
                        Node input = node.Inputs[next];
                        if (!visited.Add(input))
                        {
                            continue;
                        }

                        if (input.IsInput)
                        {
                            if (!inputIndices.TryGetValue(input, out int inputIndex))
                            {
                                throw new ArgumentException(
                                    $"The output {index} of the model depends on the input of the graph {input} that is not an input of the model.",
                                    nameof(outputs));
                            }

                            used[inputIndex] = true;
                        }
                        else
                        {
                            stack.Push((input, 0));
                        }
                    }
                    else
                    {
                        order.Add(node);
                    }
                }
            }

            return order;
        }

        private static Parameter[] CollectParameters(List<Node> layerNodes, string paramName)
        {
            var parameters = new List<Parameter>();
            var seen = new HashSet<Parameter>();
            foreach (Node node in layerNodes)
            {
                IReadOnlyList<Parameter> layerParameters = node.Layer!.Parameters;
                for (int index = 0; index < layerParameters.Count; index++)
                {
                    Parameter parameter = layerParameters[index]
                        ?? throw new ArgumentException($"The parameter {index} of {node.Layer} is null.", paramName);
                    if (seen.Add(parameter))
                    {
                        parameters.Add(parameter);
                    }
                }
            }

            return parameters.ToArray();
        }

        /// <summary>
        /// Compares layers by reference: a layer of the user may override Equals
        /// </summary>
        private sealed class ReferenceComparer : IEqualityComparer<ILayer>
        {
            public static readonly ReferenceComparer Instance = new ReferenceComparer();

            public bool Equals(ILayer? x, ILayer? y) => ReferenceEquals(x, y);

            public int GetHashCode(ILayer obj) => RuntimeHelpers.GetHashCode(obj);
        }
    }
}
