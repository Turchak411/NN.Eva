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
        /// Memory folder of the network: every algorithm loads and saves memory.txt there.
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
            // BProp changes the memory, a kept trainer of another algorithm would continue from the old one:
            _trainer = null;

            for (int iteration = TrainingConfiguration.StartIteration; iteration < Iteration; iteration++)
            {
                // Calculating learn-speed rate:
                var learningSpeed = 0.01 * Math.Pow(0.1, (double)iteration / 150000);

                int foreachIndex = 0;

                foreach(double[] inputSet in InputDatasets)
                {
                    string handlingErrorText = "";

                    // Handling:
                    double[] netResult = Network.Handle(inputSet, ref handlingErrorText);

                    if (netResult == null)
                    {
                        Logger.LogError(ErrorType.NonEqualsInputLengths, handlingErrorText);
                        return;
                    }

                    // Teaching:
                    try
                    {
                        Network.TeachBProp(inputSet, OutputDatasets[foreachIndex], learningSpeed);
                    }
                    catch (Exception ex)
                    {
                        Logger.LogError(ErrorType.TrainError, ex);
                        return;
                    }

                    foreachIndex++;
                }
            }

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        private void UnsafeTrainingBProp()
        {
            // BProp changes the memory, a kept trainer of another algorithm would continue from the old one:
            _trainer = null;

            for (int iteration = TrainingConfiguration.StartIteration; iteration < Iteration; iteration++)
            {
                // Calculating learn-speed rate:
                var learningSpeed = 0.01 * Math.Pow(0.1, (double)iteration / 150000);

                int foreachIndex = 0;

                foreach (double[] inputSet in InputDatasets)
                {
                    // Handling:
                    Network.HandleUnsafe(inputSet);

                    // Teaching:
                    try
                    {
                        Network.TeachBProp(inputSet, OutputDatasets[foreachIndex], learningSpeed);
                    }
                    catch (Exception ex)
                    {
                        Logger.LogError(ErrorType.TrainError, ex);
                        return;
                    }

                    foreachIndex++;
                }
            }

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        #endregion

        #region Resilient propagation 

        private void TrainingRProp()
        {
            MemoryLocation memoryLocation = NetworkMemoryLocation;

            // The previous part's network keeps its step sizes and gradients; a new one is loaded from the memory file:
            var neuralNetworkRProp = TakeTrainer<NeuralNetworkRProp>(memoryLocation.NetworkMemoryFilePath)
                                     ?? new NeuralNetworkRProp(new ActivationSigmoid {Alpha = NetworkStructure.Alpha}, NetworkStructure,
                                                               FileManager.ReadNetworkMemory(memoryLocation, MemoryLocation.NetworkMemoryFileName));

            var inputSets = InputDatasets;
            var outputSets = OutputDatasets;

            for (int iteration = TrainingConfiguration.StartIteration; iteration < TrainingConfiguration.EndIteration; iteration++)
            {
                var error = neuralNetworkRProp.Train(inputSets, outputSets);
                Console.WriteLine($"Iteration: {iteration}\t Error: {error}");
            }

            neuralNetworkRProp.SaveMemory(memoryLocation.NetworkMemoryFilePath, NetworkStructure);

            KeepTrainer(neuralNetworkRProp, memoryLocation.NetworkMemoryFilePath);

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }


        private void ParallelTrainingRProp()
        {
            MemoryLocation memoryLocation = NetworkMemoryLocation;

            // The previous part's network keeps its step sizes and gradients; a new one is loaded from the memory file:
            var neuralNetworkRProp = TakeTrainer<MultiThreadNeuralNetworkRProp>(memoryLocation.NetworkMemoryFilePath)
                                     ?? new MultiThreadNeuralNetworkRProp(new ActivationSigmoid {Alpha = NetworkStructure.Alpha}, NetworkStructure,
                                                                          FileManager.ReadNetworkMemory(memoryLocation, MemoryLocation.NetworkMemoryFileName));

            var inputSets = InputDatasets.ToArray();
            var outputSets = OutputDatasets.ToArray();

            int count = 0;
            for (int iteration = TrainingConfiguration.StartIteration; iteration < TrainingConfiguration.EndIteration; iteration++)
            {
                var error = neuralNetworkRProp.Train(inputSets, outputSets);
                if (count >= 500)
                {
                    count = 0;
                    Console.WriteLine($"Iteration: {iteration}\t Error: {error}");
                }

                count++;
            }

            neuralNetworkRProp.SaveMemory(memoryLocation.NetworkMemoryFilePath, NetworkStructure);

            KeepTrainer(neuralNetworkRProp, memoryLocation.NetworkMemoryFilePath);

            // Запись события об успешном обучении:
            LastTrainingSuccess = true;
        }

        #endregion

        #region Genetic algorithm

        private void TrainingGeneticAlg(bool unsafeMode = false)
        {
            // memory.txt is created from the clear memory if it does not exist yet (as RProp does when it reads the memory):
            string memoryFilePath = FileManager.GetNetworkMemoryPath(NetworkMemoryLocation, MemoryLocation.NetworkMemoryFileName);

            // The previous part's teacher continues with its population; a new one creates it from the memory file:
            GeneticAlgorithmTeacher geneticAlgTeacher = TakeTrainer<GeneticAlgorithmTeacher>(memoryFilePath)
                                                        ?? new GeneticAlgorithmTeacher
                                                        {
                                                            NetworkStructure = NetworkStructure,
                                                            InputDatasets = InputDatasets.ToList(),
                                                            OutputDatasets = OutputDatasets.ToList()
                                                        };

            geneticAlgTeacher.StartTraining(TrainingConfiguration.EndIteration - TrainingConfiguration.StartIteration,
                                            unsafeMode,
                                            memoryFilePath);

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
