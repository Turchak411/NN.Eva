using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using NN.Eva.Core;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Inference does not change the network and can run in parallel; it does not disturb training (5.3)
    /// </summary>
    public class UnitTestThreadSafety
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 5, 1 } };

        private static readonly double[][] Inputs = { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } };

        private static readonly double[][] Outputs = { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } };

        private string _folder;

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ThreadSafetyTest");

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            _memoryLocation = new MemoryLocation(Path.Combine(_folder, "Memory"));
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        private NeuralNetwork CreateNetwork()
        {
            return new NeuralNetwork(FileManager.ReadClearMemory(_memoryLocation), Structure);
        }

        private static double[] HandleAll(NeuralNetwork network)
        {
            string errorText = "";
            return Inputs.Select(input => network.Handle(input, ref errorText)[0]).ToArray();
        }

        /// <summary>
        /// Runs the action in other threads until the returned object is disposed
        /// </summary>
        private static IDisposable RunInBackground(Action action, int threadsCount = 2)
        {
            var cancellation = new CancellationTokenSource();

            Task[] tasks = Enumerable.Range(0, threadsCount)
                                     .Select(_ => Task.Run(() =>
                                     {
                                         while (!cancellation.IsCancellationRequested)
                                         {
                                             action();
                                         }
                                     }))
                                     .ToArray();

            return new Stopper(() =>
            {
                cancellation.Cancel();
                Task.WaitAll(tasks);
            });
        }

        private sealed class Stopper : IDisposable
        {
            private readonly Action _stop;

            public Stopper(Action stop) => _stop = stop;

            public void Dispose() => _stop();
        }

        [Test]
        public void BProp_HandleBeforeTeaching_DoesNotChangeTraining()
        {
            NeuralNetwork withoutHandle = CreateNetwork();
            NeuralNetwork withHandle = CreateNetwork();

            for (int epoch = 0; epoch < 20; epoch++)
            {
                for (int i = 0; i < Inputs.Length; i++)
                {
                    // Before, TeachBProp used the answers stored by the last Handle - here for another input
                    string errorText = "";
                    withHandle.Handle(Inputs[(i + 1) % Inputs.Length], ref errorText);

                    withoutHandle.TeachBProp(Inputs[i], Outputs[i], 0.5);
                    withHandle.TeachBProp(Inputs[i], Outputs[i], 0.5);
                }
            }

            CollectionAssert.AreEqual(HandleAll(withoutHandle), HandleAll(withHandle));
        }

        [Test]
        public void BProp_HandleFromOtherThreads_DoesNotChangeTraining()
        {
            NeuralNetwork alone = CreateNetwork();
            NeuralNetwork disturbed = CreateNetwork();

            for (int epoch = 0; epoch < 200; epoch++)
            {
                for (int i = 0; i < Inputs.Length; i++)
                {
                    alone.TeachBProp(Inputs[i], Outputs[i], 0.5);
                }
            }

            // The answers of Handle during training are not checked: the weights change under it
            using (RunInBackground(() => disturbed.HandleUnsafe(Inputs[3])))
            {
                for (int epoch = 0; epoch < 200; epoch++)
                {
                    for (int i = 0; i < Inputs.Length; i++)
                    {
                        disturbed.TeachBProp(Inputs[i], Outputs[i], 0.5);
                    }
                }
            }

            CollectionAssert.AreEqual(HandleAll(alone), HandleAll(disturbed));
        }

        [TestCase(false)]
        [TestCase(true)]
        public void RProp_ComputeFromOtherThreads_DoesNotChangeTraining(bool parallel)
        {
            NetworkMemory memory = FileManager.ReadClearMemory(_memoryLocation);

            NeuralNetworkRProp Create() => parallel
                ? new MultiThreadNeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, memory)
                : new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, memory);

            NeuralNetworkRProp alone = Create();
            NeuralNetworkRProp disturbed = Create();

            for (int epoch = 0; epoch < 100; epoch++)
            {
                alone.Train(Inputs, Outputs);
            }

            using (RunInBackground(() => disturbed.Compute(Inputs[3])))
            {
                for (int epoch = 0; epoch < 100; epoch++)
                {
                    disturbed.Train(Inputs, Outputs);
                }
            }

            foreach (double[] input in Inputs)
            {
                CollectionAssert.AreEqual(alone.Compute(input), disturbed.Compute(input));
            }
        }

        [Test]
        public void Handle_ParallelCalls_SameAsSequential()
        {
            NeuralNetwork network = CreateNetwork();
            double[] expected = HandleAll(network);

            var results = new ConcurrentBag<double[]>();

            Parallel.For(0, 2000, _ => results.Add(HandleAll(network)));

            ClassicAssert.IsTrue(results.All(result => result.SequenceEqual(expected)));
        }

        [Test]
        public void Service_HandleDuringTraining_SeesOnlyWholeIterations()
        {
            const int iterations = 150;

            string inputPath = Path.Combine(_folder, "input.txt");
            string outputPath = Path.Combine(_folder, "output.txt");
            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            var service = new ServiceEvaNN();
            ClassicAssert.IsTrue(service.CreateNetwork(_memoryLocation.FolderPath, Structure));

            // The networks after every whole iteration, trained the same way without Handle from other threads:
            var expectedAnswers = new HashSet<double>();
            var teacher = new SingleNetworkTeacher
            {
                Network = CreateNetwork(),
                NetworkStructure = Structure,
                InputDatasets = Inputs,
                OutputDatasets = Outputs,
                MemoryLocation = new MemoryLocation(Path.Combine(_folder, "Reference"))
            };
            Directory.CreateDirectory(teacher.MemoryLocation.FolderPath);

            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = 0,
                EndIteration = iterations,
                LearningRate = 0.5,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath
            };

            string errorText = "";
            double finalAnswer = 0;
            expectedAnswers.Add(teacher.Network.Handle(Inputs[3], ref errorText)[0]);

            for (int i = 0; i < iterations; i++)
            {
                teacher.TrainingConfiguration = configuration.ForPart(i, i + 1);
                teacher.Train();
                finalAnswer = teacher.Network.Handle(Inputs[3], ref errorText)[0];
                expectedAnswers.Add(finalAnswer);
            }

            // Handle from another thread during training of the service:
            var answers = new ConcurrentBag<double>();

            using (RunInBackground(() =>
            {
                double[] answer = service.Handle(Inputs[3]);
                answers.Add(answer == null ? double.NaN : answer[0]);
            }, 1))
            {
                service.Train(configuration, false, iterationsToPause: 1);
            }

            ClassicAssert.Greater(answers.Count, 0);

            // Before, Handle used the network trained in place and could see partially changed weights:
            double[] unexpected = answers.Where(answer => !expectedAnswers.Contains(answer)).Distinct().ToArray();
            ClassicAssert.IsEmpty(unexpected, "Every answer is the answer of the network after a whole number of iterations");

            ClassicAssert.AreEqual(finalAnswer, service.Handle(Inputs[3])[0]);
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        public void Service_TwoTrainingsAtOnce_RunOneAfterAnother(TrainingAlgorithmType algorithm)
        {
            string inputPath = Path.Combine(_folder, "input.txt");
            string outputPath = Path.Combine(_folder, "output.txt");
            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            var service = new ServiceEvaNN();
            ClassicAssert.IsTrue(service.CreateNetwork(_memoryLocation.FolderPath, Structure));

            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = 0,
                EndIteration = 200,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath
            };

            string errorLogsFolder = Path.Combine(".logs", "errorLogs");
            int errorLogsCount = Directory.Exists(errorLogsFolder) ? Directory.GetFiles(errorLogsFolder).Length : 0;

            // Before, both trainings wrote the same memory file and the same network at once:
            Task[] trainings = Enumerable.Range(0, 3)
                                         .Select(_ => Task.Run(() => service.Train(configuration, false, iterationsToPause: 50)))
                                         .ToArray();
            Task.WaitAll(trainings);

            ClassicAssert.AreEqual(errorLogsCount, Directory.Exists(errorLogsFolder) ? Directory.GetFiles(errorLogsFolder).Length : 0,
                            "No training failed");
            ClassicAssert.IsTrue(new MemoryChecker().IsValid(_memoryLocation.NetworkMemoryFilePath, Structure));
            ClassicAssert.IsNotNull(service.Handle(Inputs[3]));
        }
    }
}
