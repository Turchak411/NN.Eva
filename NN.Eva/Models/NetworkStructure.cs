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

        public NetworkStructure(RLConfigModel rlConfigModel, int inputDataVectorLength)
        {
            InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength;
        }

        public NetworkStructure(RLConfigModelTraining rlConfigModel, int inputDataVectorLength)
        {
            InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength;
        }
    }
}
