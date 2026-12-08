using System.Collections.Generic;
using System.Linq;
using NN.Eva.Models;

namespace NN.Eva.Core.GeneticAlgorithm
{
    public class LayerGeneticAlg
    {
        public List<NeuronGeneticAlg> NeuronList { get; set; } = new List<NeuronGeneticAlg>();

        /// <summary>
        /// Layer from weights only: every bias is the constant 0.5 · (-1), the activation function - sigmoid with α = 1 (as before)
        /// </summary>
        public LayerGeneticAlg((int, int) weightsOnLayer, List<double> weights, int neuronsCount)
            : this(weightsOnLayer, weights, neuronsCount, -1, ActivationFunction.Sigmoid, 1.0) { }

        /// <summary>
        /// Layer from a chromosome
        /// </summary>
        /// <param name="biasesStart">Index of the bias of the layer's first neuron in the chromosome; -1 - the constant bias 0.5 · (-1)</param>
        internal LayerGeneticAlg((int, int) weightsOnLayer, List<double> weights, int neuronsCount, int biasesStart,
                                 ActivationFunction activationFunction, double alpha)
        {
            int indexIntWeightList = weightsOnLayer.Item1;

            for (int i = 0; i < neuronsCount; i++)
            {
                int countOfNeuronWeight = weightsOnLayer.Item2 / neuronsCount;

                NeuronGeneticAlg neuron = new NeuronGeneticAlg
                {
                    OffsetValue = biasesStart < 0 ? 0.5 : Neuron.BiasOffsetValue,
                    OffsetWeight = biasesStart < 0 ? -1 : weights[biasesStart + i],
                    ActivationFunctionType = activationFunction,
                    Alpha = alpha,
                    Weights = weights.GetRange(indexIntWeightList, countOfNeuronWeight).ToArray()
                };

                indexIntWeightList += countOfNeuronWeight;

                NeuronList.Add(neuron);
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
