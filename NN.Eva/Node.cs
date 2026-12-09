using System;
using System.Collections.Generic;
using NN.Eva.Layers;

namespace NN.Eva
{
    /// <summary>
    /// Node of the graph of a model: an input of the graph (<see cref="Graph.Input"/>) or a layer called on other nodes
    /// (<see cref="Graph.Call"/>). A node knows the shape of its value for one example, without the batch
    /// </summary>
    /// <remarks>
    /// A node is immutable, and its inputs are created before it, so the graph has no cycles. A node has one output;
    /// a model has several (<see cref="Model.Create(IReadOnlyList{Node}, IReadOnlyList{Node}, long)"/>). A node may be used
    /// by several nodes and by several models
    /// </remarks>
    public sealed class Node
    {
        private static readonly IReadOnlyList<Node> NoInputs = Array.AsReadOnly(Array.Empty<Node>());

        /// <summary>
        /// An input of the graph
        /// </summary>
        internal Node(Shape shape)
        {
            Shape = shape;
            Inputs = NoInputs;
        }

        /// <summary>
        /// A layer called on the nodes
        /// </summary>
        internal Node(ILayer layer, Node[] inputs, Shape shape)
        {
            Layer = layer;
            Inputs = Array.AsReadOnly(inputs);
            Shape = shape;
        }

        /// <summary>
        /// The shape of the value for one example, without the batch: the input of a pass is <c>[batch, ...Shape]</c>
        /// </summary>
        public Shape Shape { get; }

        /// <summary>
        /// The layer of the node; null for an input of the graph
        /// </summary>
        public ILayer? Layer { get; }

        /// <summary>
        /// The nodes whose values are the inputs of <see cref="Layer"/>, in its order; empty for an input of the graph
        /// </summary>
        public IReadOnlyList<Node> Inputs { get; }

        /// <summary>
        /// True for an input of the graph, made by <see cref="Graph.Input"/>
        /// </summary>
        public bool IsInput => Layer == null;

        /// <summary>
        /// The layer and the shape, for example "Dense(40) [40]", or "Input [10]"
        /// </summary>
        public override string ToString()
        {
            return (Layer?.ToString() ?? "Input") + " " + Shape;
        }
    }
}
