using System;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;

namespace NN.Eva.Core
{
    public class SingleNetworkTeacher
    {
        /// <summary>
        /// The network being trained. Every algorithm starts from it, and after a successful Train() it is the trained network:
        /// BProp trains this object, RProp, ParallelRProp and the genetic algorithm replace it with their trained network.
        /// Before, RProp and the genetic algorithm started from the memory file and did not change Network
        /// </summary>
        public NeuralNetwork Network { get; set; }

        public NetworkStructure NetworkStructure { get; set; }

        public TrainingConfiguration TrainingConfiguration { get; set; }

        public double[][] InputDatasets { get; set; }

        public double[][] OutputDatasets { get; set; }

        /// <summary>
        /// Result of the last Train() call: it is reset at the beginning of every call,
        /// so a failed call is not hidden by a successful previous one
        /// </summary>
        public bool LastTrainingSuccess { get; set; } = false;

        /// <summary>
        /// SafeMode. If true - additional checking for nullest results
        /// </summary>
        public bool SafeTrainingMode { get; set;} = true;

        /// <summary>
        /// Memory folder of the network: every algorithm saves memory.txt there (they start from Network, not from the file).
        /// Null - the memory folder of the last created network (FileManager.MemoryFolderPath), as in previous versions
        /// </summary>
        internal MemoryLocation MemoryLocation { get; set; }

        private MemoryLocation NetworkMemoryLocation => MemoryLocation ?? FileManager.GetGlobalMemoryLocation();

        private int Iteration = 0;

        #region Trainer kept between Train() calls

        // RProp and ParallelRProp keep step sizes and previous gradients, the genetic algorithm - its population.
        // Before, every part of training split by iterationsToPause created a new trainer, so the state was reset
        // and the result depended on iterationsToPause. Now a part that continues the previous one
        // (see IsTrainingContinued) continues with the same trainer.

        /// <summary>
        /// NeuralNetworkRProp, MultiThreadNeuralNetworkRProp or GeneticAlgorithmTeacher of the last successful part; null - none
        /// </summary>
        private object _trainer;

        private TrainingAlgorithmType _trainerAlgorithm;

        private string _trainerMemoryFilePath;

        private NetworkStructure _trainerNetworkStructure;

        private double[][] _trainerInputDatasets;

        private double[][] _trainerOutputDatasets;

        private int _trainerEndIteration;

        #endregion

        /// <summary>
        /// Training. The result is in LastTrainingSuccess; the reason of a failure is logged.
        /// A call whose StartIteration is the EndIteration of the previous successful call
        /// (with the same algorithm, structure, memory folder and datasets) continues the previous training:
        /// RProp keeps its step sizes and gradients, the genetic algorithm - its population
        /// </summary>
        public void Train()
        {
            // The result of a previous call must not be taken for the result of this one:
            LastTrainingSuccess = false;

            if (!CanTrain())
            {
                return;
            }

            Iteration = TrainingConfiguration.EndIteration;

            if(SafeTrainingMode)
            {
                StartSavedTraining(TrainingConfiguration.TrainingAlgorithmType);
            }
            else
            {
                StartUnsafeTraining(TrainingConfiguration.TrainingAlgorithmType);
            }

            // The algorithm has logged the error. The memory file is not overwritten by a network whose training was broken off:
            if (!LastTrainingSuccess)
            {
                return;
            }

            // Проведение завершающих операций после обучения модели:
            switch (TrainingConfiguration.TrainingAlgorithmType)
            {
                // В случае обучения по генетическому алгоритму - поскольку он сохраняет память сам - бездействие
                case TrainingAlgorithmType.GeneticAlg:
                case TrainingAlgorithmType.RProp:
                case TrainingAlgorithmType.ParallelRProp:
                    break;
                // В общем случае - сохранение памяти сети:
                case TrainingAlgorithmType.BProp:
                default:
                    Network.SaveMemory(NetworkMemoryLocation.NetworkMemoryFilePath, NetworkStructure);
                    break;
            }
        }

        /// <summary>
        /// Checking that there is everything to train; the reason is logged if not
        /// </summary>
        private bool CanTrain()
        {
            if (Network == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "SingleNetworkTeacher: there is no network to train (Network is null)!");
                return false;
            }

            if (TrainingConfiguration == null)
            {
                Logger.LogError(ErrorType.NoTrainingConfiguration, "SingleNetworkTeacher: TrainingConfiguration is null!");
                return false;
            }

            if (TrainingConfiguration.EndIteration == 0 || TrainingConfiguration.EndIteration - TrainingConfiguration.StartIteration <= 0)
            {
                Logger.LogError(ErrorType.TrainError,
                    $"SingleNetworkTeacher: there are no iterations to train (StartIteration = {TrainingConfiguration.StartIteration}, EndIteration = {TrainingConfiguration.EndIteration})!");
                return false;
            }

            if (InputDatasets == null || OutputDatasets == null)
            {
                Logger.LogError(ErrorType.SetMissing, "SingleNetworkTeacher: InputDatasets or OutputDatasets is null!");
                return false;
            }

            return true;
        }

        private void StartSavedTraining(TrainingAlgorithmType trainingAlgorithm)
        {
            switch (trainingAlgorithm)
            {
                case TrainingAlgorithmType.RProp:
                    TrainingRProp();
                    break;
                case TrainingAlgorithmType.ParallelRProp:
                    ParallelTrainingRProp();
                    break;
                case TrainingAlgorithmType.GeneticAlg:
                    TrainingGeneticAlg(false);
                    break;
                case TrainingAlgorithmType.BProp:
                default:
                    SavedTrainingBProp();
                    break;
            }
        }

        private void StartUnsafeTraining(TrainingAlgorithmType trainingAlgorithm)
        {
            switch (trainingAlgorithm)
            {
                case TrainingAlgorithmType.RProp:
                    TrainingRProp();
                    break;
                case TrainingAlgorithmType.ParallelRProp:
                    ParallelTrainingRProp();
                    break;
                case TrainingAlgorithmType.GeneticAlg:
                    TrainingGeneticAlg(true);
                    break;
                case TrainingAlgorithmType.BProp:
                default:
                    UnsafeTrainingBProp();
                    break;
            }
        }

        #region Back propagation algorithm training

        private void SavedTrainingBProp()
        {
            TrainingBProp(true);
        }

        private void UnsafeTrainingBProp()
        {
            TrainingBProp(false);
        }

        /// <param name="checkInputLengths">Safe mode: the length of every input vector is checked</param>
        private void TrainingBProp(bool checkInputLengths)
        {
            // BProp changes the memory, a kept trainer of another algorithm would continue from the old one:
            _trainer = null;

            int[] order = new int[InputDatasets.Length];

            var progressReporter = new TrainingProgressReporter(TrainingConfiguration);

            for (int iteration = TrainingConfiguration.StartIteration; iteration < Iteration; iteration++)
            {
                // Calculating learn-speed rate:
                double learningSpeed = GetLearningRate(TrainingConfiguration, iteration);

                FillOrder(order, iteration);

                double error = 0;

                foreach (int index in order)
                {
                    double[] inputSet = InputDatasets[index];

                    if (checkInputLengths && inputSet.Length != Network.InputVectorLength)
                    {
                        Logger.LogError(ErrorType.NonEqualsInputLengths,
                            String.Format("Expected by network input-vector length: {0}\nInputed data-vector length: {1}", Network.InputVectorLength, inputSet.Length));
                        return;
                    }

                    // Teaching (with its own forward pass; before, it used the answers stored by the preceding Handle):
                    try
                    {
                        error += Network.Teach(inputSet, OutputDatasets[index], learningSpeed);
                    }
                    catch (Exception ex)
                    {
                        Logger.LogError(ErrorType.TrainError, ex);
                        return;
                    }
                }

                progressReporter.Report(iteration, order.Length > 0 ? error / order.Length : 0);
            }

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        /// <summary>
        /// BProp learning rate: LearningRate · 0.1^(k / LearningRateDecayIterations), k - iterations from the start of the training.
        /// Before, 0.01 · 0.1^(iteration / 150000) from iteration 0
        /// </summary>
        internal static double GetLearningRate(TrainingConfiguration trainingConfiguration, int iteration)
        {
            if (trainingConfiguration.LearningRateDecayIterations == 0)
            {
                return trainingConfiguration.LearningRate;
            }

            int scheduleStart = trainingConfiguration.ScheduleStartIteration ?? trainingConfiguration.StartIteration;

            return trainingConfiguration.LearningRate *
                   Math.Pow(0.1, (double)(iteration - scheduleStart) / trainingConfiguration.LearningRateDecayIterations);
        }

        /// <summary>
        /// Seed of the order when ShuffleSeed is not set: chosen once for this teacher, so all parts of the training use it
        /// </summary>
        private int? _randomShuffleSeed;

        /// <summary>
        /// Order of the training examples on the iteration: the dataset order or (ShuffleTrainingSets) a random permutation
        /// that depends only on the seed and the iteration number
        /// </summary>
        private void FillOrder(int[] order, int iteration)
        {
            for (int i = 0; i < order.Length; i++)
            {
                order[i] = i;
            }

            if (!TrainingConfiguration.ShuffleTrainingSets)
            {
                return;
            }

            if (TrainingConfiguration.ShuffleSeed == null && _randomShuffleSeed == null)
            {
                _randomShuffleSeed = new Random().Next();
            }

            int seed = TrainingConfiguration.ShuffleSeed ?? _randomShuffleSeed.Value;

            Shuffle(order, new Random(unchecked(seed * 486187739 + iteration)));
        }

        /// <summary>
        /// Fisher–Yates shuffle
        /// </summary>
        internal static void Shuffle(int[] items, Random rnd)
        {
            for (int i = items.Length - 1; i > 0; i--)
            {
                int k = rnd.Next(i + 1);

                int temp = items[i];
                items[i] = items[k];
                items[k] = temp;
            }
        }

        #endregion

        #region Resilient propagation 

        private void TrainingRProp()
        {
            MemoryLocation memoryLocation = NetworkMemoryLocation;

            // The previous part's network keeps its step sizes and gradients; a new one starts from Network
            // (before, from the memory file):
            var neuralNetworkRProp = TakeTrainer<NeuralNetworkRProp>(memoryLocation.NetworkMemoryFilePath)
                                     ?? new NeuralNetworkRProp(ActivationFunctionFactory.Create(NetworkStructure), NetworkStructure,
                                                               Network.ExportParameters());

            var inputSets = InputDatasets;
            var outputSets = OutputDatasets;

            // The progress every ProgressReportInterval iterations (before, every iteration was printed):
            var progressReporter = new TrainingProgressReporter(TrainingConfiguration);

            for (int iteration = TrainingConfiguration.StartIteration; iteration < TrainingConfiguration.EndIteration; iteration++)
            {
                var error = neuralNetworkRProp.Train(inputSets, outputSets);
                progressReporter.Report(iteration, error);
            }

            TakeTrainedParameters(neuralNetworkRProp.ExportParameters(), memoryLocation.NetworkMemoryFilePath);

            KeepTrainer(neuralNetworkRProp, memoryLocation.NetworkMemoryFilePath);

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }


        private void ParallelTrainingRProp()
        {
            MemoryLocation memoryLocation = NetworkMemoryLocation;

            // The previous part's network keeps its step sizes and gradients; a new one starts from Network
            // (before, from the memory file):
            var neuralNetworkRProp = TakeTrainer<MultiThreadNeuralNetworkRProp>(memoryLocation.NetworkMemoryFilePath)
                                     ?? new MultiThreadNeuralNetworkRProp(ActivationFunctionFactory.Create(NetworkStructure), NetworkStructure,
                                                                          Network.ExportParameters());

            // The datasets are arrays already (before, they were copied on every part of the training):
            var inputSets = InputDatasets;
            var outputSets = OutputDatasets;

            // The progress every ProgressReportInterval iterations (before, every 500):
            var progressReporter = new TrainingProgressReporter(TrainingConfiguration);

            for (int iteration = TrainingConfiguration.StartIteration; iteration < TrainingConfiguration.EndIteration; iteration++)
            {
                var error = neuralNetworkRProp.Train(inputSets, outputSets);
                progressReporter.Report(iteration, error);
            }

            TakeTrainedParameters(neuralNetworkRProp.ExportParameters(), memoryLocation.NetworkMemoryFilePath);

            KeepTrainer(neuralNetworkRProp, memoryLocation.NetworkMemoryFilePath);

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        /// <summary>
        /// The network trained by RProp: saved to the memory file and taken as Network in memory
        /// (before, Network was not changed, and NetworksTeacher reloaded the trained network from the file)
        /// </summary>
        private void TakeTrainedParameters(NetworkParameters trainedParameters, string memoryFilePath)
        {
            trainedParameters.Save(memoryFilePath);
            Network = new NeuralNetwork(trainedParameters, NetworkStructure);
        }

        #endregion

        #region Genetic algorithm

        private void TrainingGeneticAlg(bool unsafeMode = false)
        {
            string memoryFilePath = NetworkMemoryLocation.NetworkMemoryFilePath;

            // The previous part's teacher continues with its population; a new one creates it from Network
            // (before, from the memory file):
            GeneticAlgorithmTeacher geneticAlgTeacher = TakeTrainer<GeneticAlgorithmTeacher>(memoryFilePath)
                                                        ?? new GeneticAlgorithmTeacher
                                                        {
                                                            NetworkStructure = NetworkStructure,
                                                            InputDatasets = InputDatasets.ToList(),
                                                            OutputDatasets = OutputDatasets.ToList()
                                                        };

            geneticAlgTeacher.Settings = TrainingConfiguration.GeneticAlgorithmSettings;

            // False - the datasets or the settings are wrong (logged), the memory file is not changed:
            if (!geneticAlgTeacher.Train(TrainingConfiguration.StartIteration,
                                         TrainingConfiguration.EndIteration - TrainingConfiguration.StartIteration,
                                         unsafeMode,
                                         memoryFilePath,
                                         new TrainingProgressReporter(TrainingConfiguration),
                                         Network.ExportParameters()))
            {
                return;
            }

            // The genetic algorithm has saved the best network to the memory file itself:
            Network = new NeuralNetwork(geneticAlgTeacher.LastSavedParameters, NetworkStructure);

            KeepTrainer(geneticAlgTeacher, memoryFilePath);

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        #endregion

        #region Keeping the trainer between Train() calls

        /// <summary>
        /// Whether this call continues the previous successful one: the same algorithm, structure, memory file and datasets,
        /// and StartIteration is the previous EndIteration
        /// </summary>
        private bool IsTrainingContinued(string memoryFilePath)
        {
            return _trainer != null &&
                   _trainerAlgorithm == TrainingConfiguration.TrainingAlgorithmType &&
                   _trainerMemoryFilePath == memoryFilePath &&
                   ReferenceEquals(_trainerNetworkStructure, NetworkStructure) &&
                   ReferenceEquals(_trainerInputDatasets, InputDatasets) &&
                   ReferenceEquals(_trainerOutputDatasets, OutputDatasets) &&
                   _trainerEndIteration == TrainingConfiguration.StartIteration;
        }

        /// <summary>
        /// The kept trainer if this call continues the previous one, otherwise null.
        /// The trainer is forgotten until the part succeeds (a failed part is not continued)
        /// </summary>
        private T TakeTrainer<T>(string memoryFilePath) where T : class
        {
            T trainer = IsTrainingContinued(memoryFilePath) ? _trainer as T : null;

            _trainer = null;

            return trainer;
        }

        private void KeepTrainer(object trainer, string memoryFilePath)
        {
            _trainer = trainer;
            _trainerAlgorithm = TrainingConfiguration.TrainingAlgorithmType;
            _trainerMemoryFilePath = memoryFilePath;
            _trainerNetworkStructure = NetworkStructure;
            _trainerInputDatasets = InputDatasets;
            _trainerOutputDatasets = OutputDatasets;
            _trainerEndIteration = TrainingConfiguration.EndIteration;
        }

        #endregion
    }
}
