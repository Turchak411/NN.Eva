using System;
using NN.Eva.Models.RL;

namespace NN.Eva.Models
{
    public class NetworkStructure
    {
        public int InputVectorLength { get; set; }

        public int[] NeuronsByLayers { get; set; }

        public double Alpha { get; set; } = 1.0;

        /// <summary>
        /// Activation function of all neurons; used by BProp, RProp, ParallelRProp and the genetic algorithm.
        /// Default - Sigmoid (before, it could not be changed). The memory file does not store it:
        /// as Alpha, pass the same value every time the network is created
        /// </summary>
        public ActivationFunction ActivationFunction { get; set; } = ActivationFunction.Sigmoid;

        public NetworkStructure() { }

        /// <summary>
        /// Structure of the network of an agent: InputVectorLength = ActionsCount + inputDataVectorLength.
        /// NeuronsByLayers is not set (null): set it before creating the agent
        /// </summary>
        [Obsolete("The base model depends on the RL models, and NeuronsByLayers stays null. Use the object initializer: " +
                  "new NetworkStructure { InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength, NeuronsByLayers = ... }. " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public NetworkStructure(RLConfigModel rlConfigModel, int inputDataVectorLength)
        {
            InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength;
        }

        /// <summary>
        /// The same as NetworkStructure(RLConfigModel, int): RLConfigModelTraining is an RLConfigModel
        /// </summary>
        [Obsolete("The base model depends on the RL models, and NeuronsByLayers stays null. Use the object initializer: " +
                  "new NetworkStructure { InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength, NeuronsByLayers = ... }. " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public NetworkStructure(RLConfigModelTraining rlConfigModel, int inputDataVectorLength)
            : this((RLConfigModel)rlConfigModel, inputDataVectorLength) { }

        /// <summary>
        /// Why a network can't be created with this structure, or null. Before, the structure was checked
        /// only when the clear memory was generated, and a wrong Alpha or ActivationFunction was not checked at all
        /// </summary>
        internal string FindProblem()
        {
            if (InputVectorLength <= 0)
            {
                return $"the input vector length is {InputVectorLength}, a positive one is expected.";
            }

            if (NeuronsByLayers == null || NeuronsByLayers.Length == 0)
            {
                return "the network structure has no layers.";
            }

            for (int i = 0; i < NeuronsByLayers.Length; i++)
            {
                if (NeuronsByLayers[i] <= 0)
                {
                    return $"layer {i} has {NeuronsByLayers[i]} neurons, a positive count is expected.";
                }
            }

            if (double.IsNaN(Alpha) || double.IsInfinity(Alpha))
            {
                return $"Alpha is {Alpha}, a finite number is expected.";
            }

            if (!Enum.IsDefined(typeof(ActivationFunction), ActivationFunction))
            {
                return $"ActivationFunction {(int)ActivationFunction} is not defined.";
            }

            return null;
        }
    }
}
