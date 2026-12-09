using System.Collections.Generic;
using System.Linq;
using NN.Eva.Models;

namespace NN.Eva.Core.GeneticAlgorithm
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class LayerGeneticAlg
    {
        public List<NeuronGeneticAlg> NeuronList { get; set; } = new List<NeuronGeneticAlg>();

        /// <summary>
        /// Layer from weights only: every bias is the constant 0.5 · (-1), the activation function - sigmoid with α = 1 (as before)
        /// </summary>
        public LayerGeneticAlg((int, int) weightsOnLayer, List<double> weights, int neuronsCount)
        {
            int indexIntWeightList = weightsOnLayer.Item1;
            int countOfNeuronWeight = weightsOnLayer.Item2 / neuronsCount;

            for (int i = 0; i < neuronsCount; i++)
            {
                NeuronList.Add(new NeuronGeneticAlg
                {
                    OffsetValue = 0.5,
                    OffsetWeight = -1,
                    ActivationFunctionType = ActivationFunction.Sigmoid,
                    Weights = weights.GetRange(indexIntWeightList, countOfNeuronWeight).ToArray()
                });

                indexIntWeightList += countOfNeuronWeight;
            }
        }

        /// <summary>
        /// Layer with weights [neuron][input] and biases [neuron] of NetworkParameters (the arrays are taken, not copied)
        /// </summary>
        internal LayerGeneticAlg(double[][] weights, double[] biases, ActivationFunction activationFunction, double alpha)
        {
            for (int i = 0; i < weights.Length; i++)
            {
                NeuronList.Add(new NeuronGeneticAlg
                {
                    OffsetValue = Neuron.BiasOffsetValue,
                    OffsetWeight = biases[i],
                    ActivationFunctionType = activationFunction,
                    Alpha = alpha,
                    Weights = weights[i]
                });
            }
        }

        public double[] Handle(double[] data)
        {
            double[] layerResultVector = new double[NeuronList.Count];

            for (int i = 0; i < layerResultVector.Length; i++)
            {
                layerResultVector[i] = NeuronList[i].Handle(data);
            }

            return layerResultVector;
        }

        public double[][] GetWeights()
        {
            double[][] weights = new double[NeuronList.Count][];

            for (int i = 0; i < NeuronList.Count; i++)
            {
                weights[i] = NeuronList[i].Weights;
            }

            return weights;
        }
    }
}
