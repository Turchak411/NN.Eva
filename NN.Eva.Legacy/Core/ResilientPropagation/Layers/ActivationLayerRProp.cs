using System;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;

namespace NN.Eva.Core.ResilientPropagation.Layers
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class ActivationLayerRProp : LayerRProp
    {
        public ActivationLayerRProp(int neuronsCount, int inputsCount, IActivationFunction function)
            : base(neuronsCount, inputsCount)
        {
            // create each neuron
            for (int i = 0; i < _neurons.Length; i++)
                _neurons[i] = new NeuronRProp(inputsCount, function);
        }

        /// <summary>
        /// Changing the activation function of the trained layer. The library does not call it:
        /// the activation function is NetworkStructure.ActivationFunction
        /// </summary>
        [Obsolete("The library does not use it: the activation function is set by NetworkStructure.ActivationFunction when the network is created. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void SetActivationFunction(IActivationFunction function)
        {
            foreach (var neuron in _neurons)
            {
                neuron.ActivationFunction = function;
            }
        }
    }
}
