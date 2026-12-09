using System;
using NN.Eva.Layers;

namespace NN.Eva
{
    /// <summary>
    /// The graph of a model, as the functional API of Keras: <see cref="Input"/> creates an input with the shape of one
    /// example, <see cref="Call"/> calls a layer on nodes and returns the node of its output. <see cref="Model.Create(Node, Node, long)"/>
    /// makes a model of the inputs and the outputs
    /// </summary>
    /// <remarks>
    /// <code>
    /// Node input = Graph.Input(new Shape(10));
    /// Node hidden = Activation.Tanh.Call(new Dense(40).Call(input));
    /// Node output = new Dense(1).Call(hidden);
    /// Model model = Model.Create(input, output, seed: 42);
    /// </code>
    /// The shapes are checked when a layer is called: <see cref="ILayer.Build"/> gets the shapes of the input nodes, and
    /// an error names the layer and the shapes at the line of the call. A layer called on several nodes uses the same
    /// parameters there (docs/GENERATIVE_PLAN.md, 2.4)
    /// </remarks>
    public static class Graph
    {
        /// <summary>
        /// An input of the graph with the shape of one example, without the batch: for example <c>new Shape(784)</c> for
        /// an image of 28×28 as a vector, <see cref="Shape.Scalar"/> for a class label
        /// </summary>
        /// <exception cref="ArgumentNullException"><paramref name="shape"/> is null</exception>
        public static Node Input(Shape shape)
        {
            return new Node(shape ?? throw new ArgumentNullException(nameof(shape)));
        }

        /// <summary>
        /// Calls the layer on the nodes: builds it for their shapes (<see cref="ILayer.Build"/>) and returns the node
        /// of its output
        /// </summary>
        /// <param name="layer">The layer</param>
        /// <param name="inputs">The nodes of the inputs of the layer, in its order</param>
        /// <returns>The node of the output of the layer, with the shape that <see cref="ILayer.Build"/> returned</returns>
        /// <exception cref="ArgumentNullException"><paramref name="layer"/>, <paramref name="inputs"/> or a node is null</exception>
        /// <exception cref="ArgumentException">No nodes, or the layer does not take their shapes: the exception of
        /// <see cref="ILayer.Build"/>, whose message names the layer, the expected and the actual shapes</exception>
        /// <exception cref="InvalidOperationException"><see cref="ILayer.Build"/> of the layer returned null</exception>
        public static Node Call(this ILayer layer, params Node[] inputs)
        {
            if (layer == null)
            {
                throw new ArgumentNullException(nameof(layer));
            }

            if (inputs == null)
            {
                throw new ArgumentNullException(nameof(inputs));
            }

            if (inputs.Length == 0)
            {
                throw new ArgumentException($"{layer} must be called on at least one node.", nameof(inputs));
            }

            var nodes = (Node[])inputs.Clone();
            var shapes = new Shape[nodes.Length];
            for (int index = 0; index < nodes.Length; index++)
            {
                Node node = nodes[index] ?? throw new ArgumentNullException(nameof(inputs), $"The node {index} of the call of {layer} is null.");
                shapes[index] = node.Shape;
            }

            Shape shape = layer.Build(shapes)
                ?? throw new InvalidOperationException($"{layer} returned no shape of the output from Build: it must return the shape or throw.");
            return new Node(layer, nodes, shape);
        }
    }
}
